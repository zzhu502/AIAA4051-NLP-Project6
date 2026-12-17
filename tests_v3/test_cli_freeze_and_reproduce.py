"""Offline unit tests for run_v3 CLI contracts, OOF guards, freeze validation, and reproduce.py."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from unittest import mock

import pytest
import torch

import reproduce
import run_v3
from tests_v3.conftest import cached_tokenizer, load_v3_cfg, make_fake_ckpt, sample_task6, tiny_t5
from v3.eval import ComputeLedger
from v3.grid import ContractError, TaskView, execute, shortest_path
from v3.model import GroundedSurvivalVerifier, SpatialPlanner


def _setup_primary_selection(tmp_path: Path, cfg: dict) -> tuple[Path, dict]:
    """Create valid dev summaries for T5 and BART and run cmd_select_primary in tmp_path."""
    runs_dir = tmp_path / cfg["paths"]["runs_dir"]
    d_t5, d_bart = runs_dir / "b_t5", runs_dir / "b_bart"
    for d in (d_t5, d_bart):
        d.mkdir(parents=True, exist_ok=True)
    (d_t5 / "summary.json").write_text(
        json.dumps(
            {
                "split": "dev",
                "mode": "explore",
                "planner_model_id": "google-t5/t5-base",
                "verifier_model_id": "google-t5/t5-base",
                "effective_config": {"stage": "e1_baselines", "verifier_stage": "e1_baselines"},
                "direct_g": {"success_rate": 0.75},
                "verify": {"macro_f1": 0.85},
                "ctrl_repair": {"success_rate": 0.80},
            }
        ),
        encoding="utf-8",
    )
    (d_bart / "summary.json").write_text(
        json.dumps(
            {
                "split": "dev",
                "mode": "explore",
                "planner_model_id": "facebook/bart-base",
                "verifier_model_id": "facebook/bart-base",
                "effective_config": {"stage": "e1_baselines", "verifier_stage": "e1_baselines"},
                "direct_g": {"success_rate": 0.65},
                "verify": {"macro_f1": 0.80},
                "ctrl_repair": {"success_rate": 0.75},
            }
        ),
        encoding="utf-8",
    )
    run_v3.cmd_select_primary(cfg, type("A", (), {"dev_run_dirs": [str(d_t5), str(d_bart)]})())
    sel = json.loads((tmp_path / cfg["paths"]["primary_selection"]).read_text(encoding="utf-8"))
    return runs_dir, sel


def _build_valid_freeze_manifest(runs_dir: Path, sel: dict) -> tuple[dict, dict]:
    """Construct a complete valid 4-system freeze manifest in tmp_path for positive/negative tests."""
    p_t5_pl, _, s_t5_pl = make_fake_ckpt(runs_dir, "ck_t5_pl", "google-t5/t5-base", "e1_baselines", kind="planner")
    p_t5, c_t5, s_t5 = make_fake_ckpt(runs_dir, "ck_t5_ver", "google-t5/t5-base", "e1_baselines", kind="verifier")
    p_ba_pl, _, s_ba_pl = make_fake_ckpt(runs_dir, "ck_bart_pl", "facebook/bart-base", "e1_baselines", kind="planner")
    p_bart, c_bart, s_bart = make_fake_ckpt(
        runs_dir, "ck_bart_ver", "facebook/bart-base", "e1_baselines", kind="verifier"
    )
    p_pl, _, s_pl = make_fake_ckpt(runs_dir, "ck_pl", "google-t5/t5-base", "e3_planner", kind="planner")
    p_full, c_full, s_full = make_fake_ckpt(
        runs_dir, "ck_pf", "google-t5/t5-base", "e4_verifier", kind="verifier", cell_lambda=1.0
    )
    p_abl, c_abl, s_abl = make_fake_ckpt(
        runs_dir, "ck_pa", "google-t5/t5-base", "phase2_ablation", kind="verifier", cell_lambda=0.0
    )
    cur_code_sha = run_v3._code_manifest_sha256()
    fm = {
        "primary_selection_sha256": sel["selection_sha256"],
        "code_manifest_sha256": cur_code_sha,
        "systems": [
            {
                "tag": "b1",
                "role": "baseline",
                "planner_dir": p_t5_pl,
                "verifier_dir": p_t5,
                "planner_ckpt_sha256": s_t5_pl,
                "verifier_ckpt_sha256": s_t5,
                "splits": ["test_id"],
                "temperature": 1.1,
                "calibration_file": c_t5,
                "search_protocol": "legacy_e1",
            },
            {
                "tag": "b2",
                "role": "baseline",
                "planner_dir": p_ba_pl,
                "verifier_dir": p_bart,
                "planner_ckpt_sha256": s_ba_pl,
                "verifier_ckpt_sha256": s_bart,
                "splits": ["test_id"],
                "temperature": 1.1,
                "calibration_file": c_bart,
                "search_protocol": "legacy_e1",
            },
            {
                "tag": "pf",
                "role": "primary_full",
                "planner_dir": p_pl,
                "verifier_dir": p_full,
                "planner_ckpt_sha256": s_pl,
                "verifier_ckpt_sha256": s_full,
                "splits": ["test_id", "test_ood", "test_7x7"],
                "temperature": 1.1,
                "calibration_file": c_full,
                "search_protocol": "v3_multiscale",
            },
            {
                "tag": "pa",
                "role": "primary_ablation",
                "planner_dir": p_pl,
                "verifier_dir": p_abl,
                "planner_ckpt_sha256": s_pl,
                "verifier_ckpt_sha256": s_abl,
                "splits": ["test_id"],
                "temperature": 1.1,
                "calibration_file": c_abl,
                "search_protocol": "v3_multiscale",
            },
        ],
    }
    refs = {
        "p_t5_pl": p_t5_pl,
        "p_t5": p_t5,
        "c_t5": c_t5,
        "s_t5_pl": s_t5_pl,
        "s_t5": s_t5,
        "p_full": p_full,
        "c_full": c_full,
        "s_full": s_full,
    }
    return fm, refs


def test_oof_fold_validation_stratification_and_leakage_rejection(tmp_path: Path, monkeypatch) -> None:
    """OOF enforces fold in {0,1}, safe paths, stratified RF sampling, and leakage rejection (P0-09)."""
    with pytest.raises(ContractError):
        run_v3._validate_oof_fold(2)

    cfg = load_v3_cfg()
    monkeypatch.setattr(run_v3, "ROOT", tmp_path)
    runs_dir = tmp_path / cfg["paths"]["runs_dir"]
    with pytest.raises(ContractError):
        run_v3._safe_oof_path(runs_dir, "../data/test_id.jsonl")
    with pytest.raises(ContractError):
        run_v3._safe_oof_path(runs_dir, "training_union_registry.jsonl")
    ledger = ComputeLedger(tmp_path / cfg["paths"]["ledger"], project_root=tmp_path)
    with pytest.raises(ContractError):
        ns_bad = type(
            "A", (), {"fold0_planner_dir": "a", "fold1_planner_dir": "b", "out_name": "ok.jsonl", "max_per_fold": 0}
        )()
        run_v3.cmd_oof_collect(cfg, ns_bad, ledger)

    rows = (
        [
            {"sample_id": f"d{i}", "rf_stratum": "rf_fail_detour", "shortest_length": 7, "canonical_env_hash": f"hd{i}"}
            for i in range(100)
        ]
        + [
            {
                "sample_id": f"r{i}",
                "rf_stratum": "rf_fail_reorder",
                "shortest_length": 6,
                "canonical_env_hash": f"hr{i}",
            }
            for i in range(100)
        ]
        + [
            {"sample_id": f"v{i}", "rf_stratum": "rf_valid", "shortest_length": 4, "canonical_env_hash": f"hv{i}"}
            for i in range(100)
        ]
    )
    picked = run_v3._stratified_sample_rows(rows, max_n=60, seed=42)
    assert {r["rf_stratum"] for r in picked} == {"rf_fail_detour", "rf_fail_reorder", "rf_valid"}

    def _fake_load(kind, ck_dir, dev, **kw):
        prov = json.loads((ck_dir / "prov.json").read_text(encoding="utf-8"))
        return None, None, {"exp": {}, "provenance": prov}

    monkeypatch.setattr(run_v3, "_load_ckpt_model", _fake_load)
    for tag, prov in (
        ("full", {"oof_exclude_fold": None, "train_d4_hashes": ["other"]}),
        ("wrong_fold", {"oof_exclude_fold": 1, "train_d4_hashes": ["other"]}),
        ("d4_leak", {"oof_exclude_fold": 0, "train_d4_hashes": ["h_eval"]}),
    ):
        d = tmp_path / tag
        d.mkdir()
        (d / "prov.json").write_text(json.dumps(prov), encoding="utf-8")
        with pytest.raises(ContractError):
            run_v3._load_oof_verified("planner", d, 0, [{"canonical_env_hash": "h_eval"}], torch.device("cpu"))


def test_oof_eval_verifier_and_double_error_quota_shortfall(tmp_path: Path, monkeypatch) -> None:
    """OOF verifier records both rollout and twin arms; OOF 2-err raises on quota shortfall (Reaudit)."""
    cfg = load_v3_cfg()
    monkeypatch.setattr(run_v3, "ROOT", tmp_path)
    runs_dir = tmp_path / cfg["paths"]["runs_dir"]
    ledger = ComputeLedger(tmp_path / cfg["paths"]["ledger"], project_root=tmp_path)

    t6 = sample_task6()
    sp6 = shortest_path(t6)
    assert sp6 is not None
    tok_t5 = cached_tokenizer("google-t5/t5-base")
    oof_dir = runs_dir / "oof"
    oof_dir.mkdir(parents=True, exist_ok=True)
    oof_row = {
        "sample_id": "oof_1",
        "task_type": "verify",
        "oof_fold": 0,
        "canonical_env_hash": "ho0",
        "task": t6.to_dict(),
        "candidate_actions": sp6,
        "exec_result": execute(t6, sp6).to_dict(),
        "source": "oof_real_rollout",
    }
    (oof_dir / "roll.jsonl").write_text(json.dumps(oof_row) + "\n", encoding="utf-8")
    tw_rows = [
        {
            "sample_id": sid,
            "task_type": "verify",
            "oof_fold": 0,
            "canonical_env_hash": h,
            "task": t6.to_dict(),
            "candidate_actions": sp6,
            "exec_result": execute(t6, sp6).to_dict(),
            "twin_pair_id": "p1",
        }
        for sid, h in (("tw_a", "ht0"), ("tw_b", "ht1"))
    ]
    ver_tiny = GroundedSurvivalVerifier(tiny_t5(tok_t5), arch="linear", gru_dim=32)
    ns_oof_v = type(
        "A",
        (),
        {
            "fold0_verifier_dir": "a",
            "fold1_verifier_dir": "b",
            "oof_file": "roll.jsonl",
            "run_id": "oof_v_check",
            "reciprocal_verify": 0,
        },
    )()
    with (
        mock.patch("run_v3._device", return_value=torch.device("cpu")),
        mock.patch("run_v3.load_split", return_value=tw_rows),
        mock.patch("run_v3._load_oof_verified", return_value=(ver_tiny, tok_t5, {})),
    ):
        run_v3.cmd_oof_eval_verifier(cfg, ns_oof_v, ledger)
    pred_txt = (runs_dir / "oof_v_check/predictions.jsonl").read_text(encoding="utf-8")
    saved = [json.loads(ln) for ln in pred_txt.splitlines()]
    assert {r["arm"] for r in saved} == {"verify_oof", "verify_twins"}
    assert {r["sample_id"] for r in saved} == {"oof_1", "tw_a", "tw_b"}

    empty_t = TaskView(6, 6, tuple((0,) * 6 for _ in range(6)), start=(0, 0), goal=(2, 2))
    sp_e = shortest_path(empty_t)
    assert sp_e is not None
    tr_no_coll = [
        {
            "sample_id": f"ge{f}",
            "task_type": "generate",
            "rf_stratum": "rf_valid",
            "shortest_length": 4,
            "oof_fold": f,
            "canonical_env_hash": f"h{f}",
            "task": empty_t.to_dict(),
            "reference_actions": sp_e,
        }
        for f in (0, 1)
    ]
    ns_oof2 = type(
        "A",
        (),
        {
            "fold0_planner_dir": "a",
            "fold1_planner_dir": "b",
            "run_id": "oof2",
            "k_rounds": 1,
            "use_rem": 1,
            "per_reason": 2,
        },
    )()
    with (
        mock.patch("run_v3.load_split", return_value=tr_no_coll),
        mock.patch("run_v3._load_oof_verified", return_value=(None, None, {"repr_mode": "beta", "use_r": True})),
    ):
        with pytest.raises(ContractError, match="quota shortfall"):
            run_v3.cmd_oof_eval_2err(cfg, ns_oof2, ledger)


def test_cli_select_primary_rejects_invalid_runs_and_binds_winner(tmp_path: Path, monkeypatch) -> None:
    """cmd_select_primary rejects single runs, test splits, and mismatched P/V backbones, and binds PRIMARY (P0-10)."""
    cfg = load_v3_cfg()
    monkeypatch.setattr(run_v3, "ROOT", tmp_path)
    runs_dir = tmp_path / cfg["paths"]["runs_dir"]
    d_t5, d_bart = runs_dir / "e1_t5_dev", runs_dir / "e1_bart_dev"
    d_bad, d_mix = runs_dir / "e1_test", runs_dir / "e1_mix"
    for d in (d_t5, d_bart, d_bad, d_mix):
        d.mkdir(parents=True)
    (d_t5 / "summary.json").write_text(
        json.dumps(
            {
                "split": "dev",
                "mode": "explore",
                "planner_model_id": "google-t5/t5-base",
                "verifier_model_id": "google-t5/t5-base",
                "effective_config": {"stage": "e1_baselines", "verifier_stage": "e1_baselines"},
                "direct_g": {"success_rate": 0.70},
                "verify": {"macro_f1": 0.85},
                "ctrl_repair": {"success_rate": 0.80},
            }
        ),
        encoding="utf-8",
    )
    (d_bart / "summary.json").write_text(
        json.dumps(
            {
                "split": "dev",
                "mode": "explore",
                "planner_model_id": "facebook/bart-base",
                "verifier_model_id": "facebook/bart-base",
                "effective_config": {"stage": "e1_baselines", "verifier_stage": "e1_baselines"},
                "direct_g": {"success_rate": 0.82},
                "verify": {"macro_f1": 0.90},
                "ctrl_repair": {"success_rate": 0.88},
            }
        ),
        encoding="utf-8",
    )
    (d_bad / "summary.json").write_text(
        json.dumps(
            {
                "split": "test_id",
                "mode": "test_once",
                "planner_model_id": "google/flan-t5-base",
                "effective_config": {"stage": "e1_baselines"},
                "direct_g": {"success_rate": 0.99},
                "verify": {"macro_f1": 0.99},
                "ctrl_repair": {"success_rate": 0.99},
            }
        ),
        encoding="utf-8",
    )
    (d_mix / "summary.json").write_text(
        json.dumps(
            {
                "split": "dev",
                "mode": "explore",
                "planner_model_id": "facebook/bart-base",
                "verifier_model_id": "google-t5/t5-base",
                "effective_config": {"stage": "e1_baselines", "verifier_stage": "e1_baselines"},
                "direct_g": {"success_rate": 0.90},
                "verify": {"macro_f1": 0.90},
                "ctrl_repair": {"success_rate": 0.90},
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(ContractError):
        run_v3.cmd_select_primary(cfg, type("A", (), {"dev_run_dirs": [str(d_t5)]})())
    with pytest.raises(ContractError):
        run_v3.cmd_select_primary(cfg, type("A", (), {"dev_run_dirs": [str(d_t5), str(d_bad)]})())
    with pytest.raises(ContractError):
        run_v3.cmd_select_primary(cfg, type("A", (), {"dev_run_dirs": [str(d_t5), str(d_mix)]})())

    run_v3.cmd_select_primary(cfg, type("A", (), {"dev_run_dirs": [str(d_t5), str(d_bart)]})())
    mid, rev, b_lr, h_lr = run_v3._resolve_model_and_lrs(cfg, cfg["planner_exps"]["e3_primary_full"])
    assert mid == "facebook/bart-base" and rev == cfg["pinned_revisions"]["facebook/bart-base"]
    assert b_lr == 5e-5 and h_lr == 5e-4


def test_cli_pilot_respects_experiment_architecture_flags(tmp_path: Path, monkeypatch) -> None:
    """cmd_pilot forwards exact planner/verifier architectural switches from configs/v3.json (Reaudit)."""
    cfg = load_v3_cfg()
    monkeypatch.setattr(run_v3, "ROOT", tmp_path)
    _setup_primary_selection(tmp_path, cfg)
    ledger = ComputeLedger(tmp_path / cfg["paths"]["ledger"], project_root=tmp_path)

    t6 = sample_task6()
    sp6 = shortest_path(t6)
    assert sp6 is not None
    tok_t5 = cached_tokenizer("google-t5/t5-base")
    fake_tr = [
        {
            "sample_id": f"g{i}",
            "task_type": "generate",
            "rf_stratum": "rf_valid",
            "task": t6.to_dict(),
            "reference_actions": sp6,
        }
        for i in range(6)
    ] + [
        {
            "sample_id": f"v{i}",
            "task_type": "verify",
            "task": t6.to_dict(),
            "candidate_actions": sp6,
            "exec_result": execute(t6, sp6).to_dict(),
        }
        for i in range(15)
    ]
    seen: dict = {}

    def _mk_pl(mid, **kw):
        seen["pl"] = kw
        return SpatialPlanner(tiny_t5(tok_t5), use_2d_pos=kw["use_2d_pos"], use_affordance=kw["use_affordance"])

    def _mk_ver(mid, **kw):
        seen["ver"] = kw
        return GroundedSurvivalVerifier(
            tiny_t5(tok_t5), arch=kw["arch"], gru_dim=kw["gru_dim"], use_2d_pos=kw["use_2d_pos"]
        )

    ns_pilot = type("A", (), {"planner_exp": "e2_primary_alpha", "verifier_exp": "e1_t5_linear"})()
    with (
        mock.patch("run_v3.load_split", return_value=fake_tr),
        mock.patch("run_v3.SpatialPlanner", side_effect=_mk_pl),
        mock.patch("run_v3.GroundedSurvivalVerifier", side_effect=_mk_ver),
    ):
        run_v3.cmd_pilot(cfg, ns_pilot, ledger)
    assert seen["pl"]["use_2d_pos"] is False and seen["pl"]["use_affordance"] is False
    assert seen["ver"]["arch"] == "linear"


def test_cli_readonly_trace_does_not_create_ledger(tmp_path: Path) -> None:
    """run_v3.cmd_trace reads saved summaries without creating or modifying the compute ledger (P1-11)."""
    runs_d = tmp_path / "artifacts/v3/runs/demo"
    runs_d.mkdir(parents=True)
    (runs_d / "summary.json").write_text(json.dumps({"arm_s": {"success_rate": 0.93}}), encoding="utf-8")
    ledger_p = tmp_path / "artifacts/v3/cost_ledger.jsonl"
    fake_cfg = {"paths": {"runs_dir": str(runs_d.parent), "ledger": str(ledger_p)}}
    run_v3.cmd_trace(fake_cfg, type("A", (), {"run": "demo", "metric": None, "sample": None, "arm": None})())
    assert not ledger_p.exists()


def test_freeze_manifest_rejects_mismatched_hashes_roles_and_ablation_drift(tmp_path: Path, monkeypatch) -> None:
    """Freeze validator rejects empty, duplicate, code-drifted, single-factor-broken, T<1, or swapped-role manifests."""
    cfg = load_v3_cfg()
    monkeypatch.setattr(run_v3, "ROOT", tmp_path)
    with pytest.raises(ContractError):
        run_v3._validate_freeze_manifest(cfg, {})

    runs_dir, sel = _setup_primary_selection(tmp_path, cfg)
    valid_fm, refs = _build_valid_freeze_manifest(runs_dir, sel)

    same4_fm = {
        "primary_selection_sha256": sel["selection_sha256"],
        "code_manifest_sha256": valid_fm["code_manifest_sha256"],
        "systems": [
            {
                "tag": tag,
                "role": role,
                "planner_dir": refs["p_t5_pl"],
                "verifier_dir": refs["p_t5"],
                "planner_ckpt_sha256": refs["s_t5_pl"],
                "verifier_ckpt_sha256": refs["s_t5"],
                "splits": ["test_id", "test_ood"],
                "temperature": 1.1,
                "calibration_file": refs["c_t5"],
            }
            for tag, role in (("A", "baseline"), ("B", "baseline"), ("C", "primary_full"), ("D", "primary_ablation"))
        ],
    }
    with pytest.raises(ContractError):
        run_v3._validate_freeze_manifest(cfg, same4_fm)

    m_code = copy.deepcopy(valid_fm)
    m_code["code_manifest_sha256"] = "0" * 64
    with pytest.raises(ContractError, match="code_manifest_sha256"):
        run_v3._validate_freeze_manifest(cfg, m_code)

    m_abl = copy.deepcopy(valid_fm)
    m_abl["systems"][3]["verifier_dir"] = refs["p_full"]
    m_abl["systems"][3]["verifier_ckpt_sha256"] = refs["s_full"]
    m_abl["systems"][3]["calibration_file"] = refs["c_full"]
    m_abl["systems"][3]["soft_lambda"] = 9.0
    with pytest.raises(ContractError, match="Single-factor ablation"):
        run_v3._validate_freeze_manifest(cfg, m_abl)

    m_temp = copy.deepcopy(valid_fm)
    m_temp["systems"][2]["temperature"] = 0.9999995
    with pytest.raises(ContractError, match="temperature"):
        run_v3._validate_freeze_manifest(cfg, m_temp)

    m_role = copy.deepcopy(valid_fm)
    m_role["systems"][0]["planner_dir"] = m_role["systems"][0]["verifier_dir"]
    m_role["systems"][0]["planner_ckpt_sha256"] = m_role["systems"][0]["verifier_ckpt_sha256"]
    with pytest.raises(ContractError, match="Planner checkpoint"):
        run_v3._validate_freeze_manifest(cfg, m_role)

    m_proto = copy.deepcopy(valid_fm)
    m_proto["systems"][0]["search_protocol"] = "bogus_proto"
    with pytest.raises(ContractError, match="search_protocol"):
        run_v3._validate_freeze_manifest(cfg, m_proto)


def test_cmd_test_once_aborts_before_locking_on_invalid_manifest(tmp_path: Path, monkeypatch) -> None:
    """Invalid freeze manifest must fail before acquiring the one-shot lock or reading sealed splits."""
    cfg = load_v3_cfg()
    monkeypatch.setattr(run_v3, "ROOT", tmp_path)
    runs_dir, sel = _setup_primary_selection(tmp_path, cfg)
    ledger = ComputeLedger(tmp_path / cfg["paths"]["ledger"], project_root=tmp_path)

    bad_empty = tmp_path / "artifacts/v3/bad_empty.json"
    bad_empty.write_text("{}", encoding="utf-8")
    with pytest.raises(ContractError):
        run_v3.cmd_test_once(
            cfg,
            type("A", (), {"freeze_manifest": str(bad_empty), "unlock_sealed_test": True, "confirm_once": True})(),
            ledger,
        )
    assert not (tmp_path / cfg["paths"]["sealed_lock"]).exists()

    valid_fm, _ = _build_valid_freeze_manifest(runs_dir, sel)
    valid_fm["systems"][0]["k_rounds"] = "bad"
    fm_p = tmp_path / "artifacts/v3/bad_k.json"
    fm_p.write_text(json.dumps(valid_fm), encoding="utf-8")
    with (
        mock.patch("run_v3.acquire_sealed_test_lock") as m_acq,
        mock.patch("run_v3.build_sealed_v3_test_splits") as m_bld,
        mock.patch("run_v3.load_split") as m_ld,
    ):
        with pytest.raises(ContractError):
            run_v3.cmd_test_once(
                cfg,
                type("A", (), {"freeze_manifest": str(fm_p), "unlock_sealed_test": True, "confirm_once": True})(),
                ledger,
            )
        assert m_acq.call_count == 0 and m_bld.call_count == 0 and m_ld.call_count == 0


def test_cmd_test_once_preserves_missing_clusters_and_isolates_optional_splits(tmp_path: Path, monkeypatch) -> None:
    """cmd_test_once keeps missing predictions in bootstrap denominator, skips broken optional 7x7, and logs CPU."""
    cfg = load_v3_cfg()
    monkeypatch.setattr(run_v3, "ROOT", tmp_path)
    runs_dir, sel = _setup_primary_selection(tmp_path, cfg)
    valid_fm, _ = _build_valid_freeze_manifest(runs_dir, sel)
    fm_p = tmp_path / "artifacts/v3/ok_fm.json"
    fm_p.write_text(json.dumps(valid_fm), encoding="utf-8")
    ledger = ComputeLedger(tmp_path / cfg["paths"]["ledger"], project_root=tmp_path)

    t6 = sample_task6()
    sp6 = shortest_path(t6)
    assert sp6 is not None
    g4 = [
        {
            "sample_id": f"id_g_{i}",
            "task_type": "generate",
            "canonical_env_hash": f"d4_{i}",
            "task": t6.to_dict(),
            "reference_actions": sp6,
        }
        for i in range(4)
    ]

    def _fake_eval_split(c, ns, led, *, mode, split, auth=None):
        rd = runs_dir / ns.run_id
        rd.mkdir(parents=True, exist_ok=True)
        preds = [{"sample_id": f"id_g_{i}", "arm": "arm_s", "final_actions": sp6} for i in range(3)]
        (rd / "predictions.jsonl").write_text("\n".join(json.dumps(x) for x in preds) + "\n", encoding="utf-8")
        return {}

    def _fake_load_opt_fail(d_dir, sp, *, mode, auth=None, project_root=None):
        if sp == "test_7x7":
            raise OSError("Simulated corrupt optional test_7x7 file")
        return g4

    with (
        mock.patch("run_v3._git_dirty", return_value=False),
        mock.patch("run_v3.build_sealed_v3_test_splits", return_value={"ok": True}),
        mock.patch("run_v3.load_split", side_effect=_fake_load_opt_fail),
        mock.patch("run_v3.audit_upstream_parity", return_value={"parity": "100%"}),
        mock.patch("run_v3.cmd_eval_split", side_effect=_fake_eval_split),
    ):
        run_v3.cmd_test_once(
            cfg,
            type("A", (), {"freeze_manifest": str(fm_p), "unlock_sealed_test": True, "confirm_once": True})(),
            ledger,
        )
    boot_s = json.loads((runs_dir / "sealed_bootstrap_primary_vs_ablation/summary.json").read_text(encoding="utf-8"))
    assert boot_s["test_id_arm_s_bootstrap"]["n_clusters"] == 4
    assert boot_s["eval_status"]["sealed_pf_test_7x7"]["status"] == "skipped_unavailable"
    led_rows = [json.loads(ln) for ln in (tmp_path / cfg["paths"]["ledger"]).read_text(encoding="utf-8").splitlines()]
    stages = {r["stage"] for r in led_rows}
    assert "sealed_data_build" in stages and "sealed_bootstrap" in stages


def test_reproduce_readonly_audit_and_trace_smoke(capsys) -> None:
    """Verify reproduce.py read-only full Gate 4 audit and single-case trace run cleanly on frozen artifacts."""
    reproduce.cmd_audit_all(strict=False)
    out = capsys.readouterr().out
    assert "15/15" in out and "Stage-2 union: 4000/4000" in out and "8.558406/20.0 GPU-h" in out
    reproduce.cmd_trace("sealed_primary_full_test_ood", "test_ood_r_015", arm="ctrl_repair")
    trace_out = capsys.readouterr().out
    assert "test_ood_r_015" in trace_out and "valid=True" in trace_out
