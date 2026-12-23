"""Generate IEEE TCSVT vector figures, main booktabs tables, and extended supplementary tables."""

from __future__ import annotations

import argparse
import json
import math
import pathlib
import sys

import numpy as np

TCSVT_DIR = pathlib.Path(__file__).resolve().parents[1]
REPO_ROOT = TCSVT_DIR.parents[1]
SCRIPTS_DIR = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS_DIR))

from make_fig1 import build_fig1
from make_fig2 import build_fig2
from make_fig3 import build_fig3
from make_fig4 import build_fig4
from make_fig5 import build_fig5
from make_orcid_icon import build_orcid_icon
from make_supp_fig1 import build_supp_fig1
from build_part3_tables import num, table, write_part3_tables

LOCK_PATH = TCSVT_DIR / "path_c_numbers_lock.json"
FIG_DIR = TCSVT_DIR / "figures"
TAB_DIR = TCSVT_DIR / "tables"
SUPP_DIR = TCSVT_DIR / "supp_tables"


def tex_escape(s: str) -> str:
    return (
        s.replace("\\", "\\textbackslash{}")
        .replace("_", "\\_")
        .replace("%", "\\%")
        .replace("&", "\\&")
        .replace("#", "\\#")
    )


# ---------------------------------------------------------------------------
# Booktabs Tables (Main + Supplementary)
# ---------------------------------------------------------------------------

def write_tables(lock: dict) -> list[pathlib.Path]:
    paths: list[pathlib.Path] = []
    part3 = json.loads((TCSVT_DIR / "part3_numbers_lock.json").read_text(encoding="utf-8"))
    audit = json.loads((TCSVT_DIR / "audit_closure_lock.json").read_text(encoding="utf-8"))
    gpu = json.loads((TCSVT_DIR / "gpu_closure_lock.json").read_text(encoding="utf-8"))
    round2 = json.loads((TCSVT_DIR / "audit_round2_lock.json").read_text(encoding="utf-8"))
    ledgers = audit["ledgers"]
    audit_c2 = audit["c2"]
    fake = part3["cpu_faketensor"]["methods"]["fake"]
    b = lock["baseline_32g"]
    c2 = lock["c2_unseen_generalization"]
    c3 = lock["c3_oom_allocator"]
    c1 = lock["c1_modern_runtime"]
    c4 = lock["c4_internvl"]
    ft = c2["frozen_transfer_analysis"]
    loco = c2["loco_analysis"]

    # tab1_study_matrix.tex
    tab1 = TAB_DIR / "tab1_study_matrix.tex"
    tab1.write_text(
        rf"""\begin{{table*}}[!t]
\centering
\caption{{Execution Matrix for the Baseline, Generalization, Capacity, Diagnostic, and Runtime-Transfer Studies.}}
\label{{tab:study_matrix}}
\footnotesize
\setlength{{\tabcolsep}}{{1.2pt}}
\begin{{tabular}}{{@{{}}llllrll@{{}}}}
\toprule
Study & Backbones & Runtime & Clips / Scope & Cells (Runs) & Bottleneck & Outcome / Status \\
\midrule
StreamingBench replay & OV 0.5B & 4.45 & 498 videos + 60 QA (784) & -- (2,495+60) & 4K FIFO / 784 & 4K $p{{=}}0.439$; 784 $-38.27$~MiB \\
Anchor and budget sweep & OV 0.5B, 7B & 4.45 & Clips 453 + 245 & 21 (21) & VT/CP/QD & Raw/cal. 16/16 (26.56) \\
Transition brackets & OV 0.5B, 7B & 4.45 & 6 held-out schedules & 14 (14) & VT/CP/QD & Raw 13/14; cal. 14/14 (8.27) \\
Interventions and latency & OV 0.5B, 7B & 4.45 & 50 QA $\times$ 2; 5 QA $\times$ 2 $\times$ 12 & 100 + 120 & all/native & 100 + 10 ($\times$12); 7B $p{{=}}0.0010$ \\
Unseen clips (C2) & OV 0.5B, 7B & 4.45 & 24 unseen + 2 switches & 76 (152) & VT/CP/QD & Raw 53/72; cal. {c2['cal_stage_acc']}; 4/4 switches \\
Capacity boundary (C3) & OV 7B & 4.45 & Clip 245, 16/24~GiB caps & 17 $\times$ 2 (34) & VT/CP/post-QA & {c3['summary']['ok_runs']} OK / {c3['summary']['oom_runs']} OOM (0.00 diff.) \\
Runtime transfer (C1) & OV 0.5B, 7B & 4.57.1 & Clip 245, $J{{=}}0$ RoPE & 10 (20) & VT/CP & {c1['summary']['cal_stage_acc']}; corrected {c1['post_hoc_457_lifecycle_diff']['stage_acc']} ({c1['post_hoc_457_lifecycle_diff']['median_abs_err_mib']:.2f}) \\
Cross-architecture (C4) & IV3 1B, 8B & 4.57.1 & 4 clips & 16 (32) & VT/CP & {c4['summary']['raw_stage_acc']}; corrected {c4['post_hoc_457_lifecycle_diff']['stage_acc']} ({c4['post_hoc_457_lifecycle_diff']['median_abs_err_mib']:.2f}) \\
CPU comparison & OV 0.5B, 7B & 4.45 & 102 evaluation cells & 102 (1) & Stage/peak & FakeTensor 86/102 raw, 73/102 cal. \\
Schedule causality (G1) & OV 0.5B & 4.45 & 8 unseen clips & 72 (72) & CP/QD/VT & 71 OK; 1 guard, fixed-$Q$ 0/8 flips \\
Allocator and RoPE (G2) & OV 0.5B, 7B & 4.45 & 5 allocator configs + probes & 35 (35) & Alloc./RoPE & 27 OK; 8 OOM \\
Max-shape probe (G3) & OV 0.5B, 7B & 4.45 & Max-shape cells & 16 (16) & Peak only & 15 OK; 1 guard \\
Prospective transfer (G4) & OV / IV3 & 4.57.1 & 12 dev + 128 held out & 140 (140) & Stage/peak & 140 OK; full 120/128 cal. \\
GPU follow-up (P1--P4) & OV / IV3 & 4.45/4.57.1 & Snapshots, rotary, timing & 79 (79) & Diagnostics & 79 OK; post-hoc 128/128 cal. \\
\bottomrule
\end{{tabular}}
\par\smallskip\footnotesize OV = LLaVA-OneVision; IV3 = InternVL3. Errors in MiB; CPU analytical 82/102 raw, 95/102 cal.
\end{{table*}}
""",
        encoding="utf-8",
    )
    paths.append(tab1)

    # tab2_calibration_mitigations.tex
    anchors = {a["arm"]: a for a in b["merged"]["anchors"]}
    t2_lines = []
    for arm, lbl, pairs in [
        ("native", "Native", 24),
        ("logits16", r"Logits (\texttt{logits16})", 24),
        ("capture", r"Logits + capture", 24),
        ("share_rope", r"Logits + shared RoPE", 1),
        ("all", r"Full stack (\texttt{all})", 1),
    ]:
        a = anchors[arm]
        stage = {"chunk_prefill": "CP", "vision_tower": "VT"}[a["stage"]]
        t2_lines.append(
            f"{lbl} & {a['allocated_mib']:,.2f} & {a['reserved_mib']:,.0f} & {a['allocated_reduction_pct']:.2f}\\% & {stage} & {pairs} \\\\"
        )
    tab2 = TAB_DIR / "tab2_calibration_mitigations.tex"
    tab2.write_text(
        r"""\begin{table}[!t]
\centering
\caption{Anchor (0.5B, $F{=}16$, $B{=}784$, Clip~453) Memory Reduction Across Cumulative Interventions.}
\label{tab:mitigations}
\footnotesize
\setlength{\tabcolsep}{1.4pt}
\begin{tabular}{@{}lrrrlr@{}}
\toprule
Arm & Alloc. (MiB) & Res. (MiB) & Save & Stage & RoPE pairs \\
\midrule
"""
        + "\n".join(t2_lines)
        + r"""
\midrule
\multicolumn{6}{@{}p{0.96\columnwidth}@{}}{\footnotesize RoPE pairs count distinct \texttt{cos}/\texttt{sin} table pairs over 24 layers. Capture and sharing build on \texttt{logits16}; shared-RoPE results are guard-conditioned. Exact 4K parity: 100/100 (50 QA $\times$ 2 scales); 10 distinct comparisons ($\times$12 repeats).} \\
\bottomrule
\end{tabular}
\end{table}
""",
        encoding="utf-8",
    )
    paths.append(tab2)

    # tab_notation_lifetimes.tex (Core notation & pinned 66bc4def tensor-lifetime map)
    tab_not = TAB_DIR / "tab_notation_lifetimes.tex"
    tab_not.write_text(
        r"""\begin{table*}[!t]
\centering
\caption{Core Notation and Tensor-Lifetime Map (Legacy \texttt{4.45.0.dev0}, \texttt{66bc4def}, and \texttt{InternVL3} Deltas).}
\label{tab:notation_lifetimes}
\scriptsize
\setlength{\tabcolsep}{1.5pt}
\begin{tabular}{@{}llllL{1.82in}@{}}
\toprule
Symbol / Term & Stage / Eq. & Exact Meaning / PyTorch Object & Shape / Formula & Allocation \& Release \\
\midrule
$W, L, d, d_h, d_{\mathrm{ff}}, V$ & All, Eq.~(1) & Weights, layers, width, head, FFN, vocab & 0.5B/7B: $24/28, 896/3584, 64/128$ & Static; $d_{\mathrm{ff}}{=}4864/18944$, $V{\approx}152\text{K}$ \\
$\kappa = 4 L H_{\mathrm{kv}} d_h$ & All, Eq.~(1) & FP16/BF16 K+V cache bytes per slot & 0.5B: 12,288~B; 7B: 57,344~B & Persistent stream ($c \le p_0{+}B$) \\
$P, J, \rho(s){=}8Ls$ & All, Eq.~(1) & RoPE len ($P_0{=}32{,}768$), copies ($J{\in}\{1,L,0\}$) & Step growth per layer ($J{=}L$) & Static (\texttt{4.45}) vs.\ $J{=}0$ (\texttt{4.57.1}) \\
$25a{+}2a{+}2m_v$ & Vision, Eq.~(3) & \texttt{hidden\_states[0..25]} + res.\ + FFN & $\sigma_{\mathrm{cap}}{=}1 \Rightarrow \max(2a{+}2m_v, 2a)$ & Drops $25a$ tuple; freed at \texttt{v\_out} \\
$28a$ vs.\ $2a$ & Vision, Eq.~(3) & 27-layer tuple + post-norm vs.\ pre-norm & 28 vs.\ $2{\times}(f,729,1152)$ FP16 & Held across ViT until slice \texttt{[-2]} \\
$28a$ vs.\ $a$ & Proj., Eq.~(4) & Unfreed ViT tuple + sliced vs.\ 1 tensor & $28a$ native, $a$ captured ($\Delta{=}27a$) & Freed after 2$\times$2 spatial pool \\
$q, n_{\mathrm{vis}}, \mu_0, \mu_1$ & Prefill, Eq.~(2) & Chunk tokens ($196F$ OV, $256F$ IV3), mask & $\mu_0{=}2q(k{+}1)$, $\mu_1{=}16q\lceil\frac{k{+}1}{8}\rceil$ & $\sigma_{\mathrm{log}}{=}1{\Rightarrow}n_{\mathrm{vis}}{=}1$; \texttt{4.57.1} drops $4qV$ \\
$31{,}744;\; 2r(\dots)$ & Comp., Eq.~(6) & \texttt{max\_pos\_emb}$-1{,}024$; rerotate buffers & $2r(d{+}12d_h{+}3H_{\mathrm{kv}}d_h)$ FP16 & Triggered $\ell_{\mathrm{pre}}{-}1>31{,}744$; per layer \\
\bottomrule
\end{tabular}
\end{table*}
""",
        encoding="utf-8",
    )
    paths.append(tab_not)

    # Expanded Supplementary Table I (adds units, InternViT-300M 24L pixel-shuffle substitutions & full release points)
    supp_s1 = SUPP_DIR / "supp_tab_s1_notation_expanded.tex"
    supp_s1.write_text(
        r"""% Section S1 Expanded Tensor-Lifetime Object Map (Units, Lifecycle Boundaries & InternVL3 Substitutions)
\begin{table*}[!t]
\centering
\caption{Expanded Core Notation, Exact Byte Units, Allocation-Release Boundaries, and \capcode{InternVL3} Vision Substitutions.}
\label{tab:supp_s1_notation}
\scriptsize
\setlength{\tabcolsep}{1.8pt}
\begin{tabular}{@{}llL{1.35in}L{1.85in}L{2.25in}@{}}
\toprule
Symbol & Units & Backbone Value & PyTorch / Transformers Object & Allocation Peak $\to$ Release Point \& \texttt{InternVL3} Delta \\
\midrule
$W$ & Bytes & OV 0.5B/7B; IV3 1B/8B & Deduplicated resident module weights & Static on GPU ($\sigma_{\mathrm{log}}$, $\sigma_{\mathrm{cap}}$ invariant); IV3 untied \texttt{lm\_head} ($\sim 259 / 1{,}037$~MiB) \\
$\kappa = 4LH_{\mathrm{kv}}d_h$ & B/slot & OV: 12,288 / 57,344~B & BF16/FP16 K+V per layer ($2 \times 2LH_{\mathrm{kv}}d_h$) & Retained in $c\le p_0{+}B$ ($p_0{=}13$ OV, $14$ IV3); \texttt{4.45} tuple slices allocate temporary extra $\kappa c$ (CP/QP) or $2\kappa c$ (QD) \\
$\rho(s) = 8Ls$ & Bytes & $192s$ (0.5B), $224s$ (7B) & \texttt{int64} \texttt{position\_ids} per layer & Built per step; dropped at forward exit (IV3/OV \texttt{4.57.1} share dynamic cache pos.) \\
$P, J$ & Slots, copies & $P_0{=}32{,}768$; $J{\in}\{1,L,0\}$ & Static \texttt{cos}/\texttt{sin\_cached} buffers ($2{\cdot}2d_h P$) & \texttt{4.45} $J{=}L$ vs.\ \texttt{shared\_rope} $J{=}1$; \texttt{4.57.1} computes dynamic RoPE ($J{=}0$, zero persistent buffer) \\
$x$ & Bytes & $2f{\cdot}3{\cdot}384^2$ (OV); $448^2$ (IV3) & Preprocessed FP16/BF16 chunk pixel tensor & Alloc.\ before ViT; held across VT, PP, and CP; freed on exit of \texttt{chunk\_prefill} \\
$a, m_v$ & Bytes/layer & $1.60$~MiB, $5.98$~MiB ($f{=}1$) & ViT hidden states ($729{\times}1152$) \& FFN ($4304$) & Native holds 25-layer tuple ($25a$) across ViT + projector ($28a$ live, $27a$ saved); \texttt{capture\_mode} sheds $25a$, keeping $2a{+}2m_v$ / $a$. $(N_{\rm id},N_{\rm vis})=(729,729)$ OV, $(0,1025)$ IV3. IV3 uses 24-layer \texttt{InternViT-300M} ($1025{\times}1024$ patches, BF16) \\
$y, z, t_f$ & Bytes, tok/f & $t_f{=}196$ (OV), $256$ (IV3) & Projected visual embeds ($qd$) vs.\ ViT ($729d$) & OV $2{\times}2$ spatial pool; IV3 $2{\times}2$ \texttt{pixel\_shuffle} ($1024 \to 256$ tokens/frame), grid $h_p=2f\cdot1024^2$ bytes + MLP \\
$\mu_0, \mu_1, \mu_{\mathrm{co}}$ & Bytes & $2q(k{+}1)$, $16q\lceil\frac{k+1}{8}\rceil$ & SDPA causal boolean/4D float mask & $\mu_1{+}\mathbf{1}_{\mu_0\ne\mu_1}\mu_0$ during aligned copy peak inside attention; $0$ when $q{=}1$ or $u{=}0$ \\
$\lambda = 6Vn$ & Bytes & $151,936$ (Qwen2 unpadded); $152,000/152,128$ (OV padded); $151,674$ (IV3) & FP16+FP32 visual/QA LM-head logits & $\sigma_{\mathrm{log}}{=}1{\Rightarrow}n_{\mathrm{vis}}{=}1$ saves $6V(q{-}1)$ in OV; \texttt{4.57.1} BF16 LM head omits $4Vn$ ($4Vq$ for $n=q$) upcast \\
\bottomrule
\end{tabular}
\end{table*}
""",
        encoding="utf-8",
    )
    paths.append(supp_s1)

    # tab_ablation_suite.tex (Baseline 32G Estimator & FakeTensor Ablations)
    diag = b["diagnostics"]
    sw_d = diag["sweep"]
    ex_d = diag["extra"]
    ft_sa_s = fake["metrics"]["sweep"]
    ft_sa_e = fake["metrics"]["extra"]
    tab_abl = TAB_DIR / "tab_ablation_suite.tex"
    tab_abl.write_text(
        rf"""\begin{{table}}[!t]
\centering
\caption{{Pinned Legacy Estimator \& \texttt{{FakeTensor}} Ablation on 32~GiB Suites (Clip~245 Sweep and 6 Transition Schedules).}}
\label{{tab:ablations_32g}}
\scriptsize
\setlength{{\tabcolsep}}{{1.1pt}}
\begin{{tabular}}{{@{{}}l@{{\hspace{{4pt}}}}rrrrrr@{{}}}}
\toprule
& \multicolumn{{3}}{{c}}{{Clip 245 (16 cells)}} & \multicolumn{{3}}{{c}}{{Transition (14 cells)}} \\
\cmidrule(lr){{2-4}}\cmidrule(lr){{5-7}}
Estimator & Stage & Med. & Max. & Stage & Med. & Max. \\
\midrule
\texttt{{FakeTensor}} (1-fwd) & -- & {sw_d['errors']['faketensor'][0]:,.2f} & {sw_d['errors']['faketensor'][1]:,.2f} & -- & {ex_d['errors']['faketensor'][0]:.2f} & {ex_d['errors']['faketensor'][1]:,.2f} \\
\texttt{{FakeTensor}} (sched.\ raw) & {ft_sa_s['raw']['hits']}/{ft_sa_s['raw']['n']} & {ft_sa_s['raw']['medae_mib']:.2f} & {ft_sa_s['raw']['maxae_mib']:,.2f} & {ft_sa_e['raw']['hits']}/{ft_sa_e['raw']['n']} & {ft_sa_e['raw']['medae_mib']:.2f} & {ft_sa_e['raw']['maxae_mib']:.2f} \\
\texttt{{FakeTensor}} (sched.\ cal.) & {ft_sa_s['cal']['hits']}/{ft_sa_s['cal']['n']} & {ft_sa_s['cal']['medae_mib']:.2f} & {ft_sa_s['cal']['maxae_mib']:,.2f} & {ft_sa_e['cal']['hits']}/{ft_sa_e['cal']['n']} & {ft_sa_e['cal']['medae_mib']:.2f} & {ft_sa_e['cal']['maxae_mib']:.2f} \\
$W+\kappa(p_0+B)+\delta_{{\mathrm{{base}}}}$ & -- & {sw_d['errors']['naive'][0]:.2f} & {sw_d['errors']['naive'][1]:,.2f} & -- & {ex_d['errors']['naive'][0]:.2f} & {ex_d['errors']['naive'][1]:.2f} \\
$W+\kappa B+\text{{vis.\ logits}}+\delta$ & -- & {sw_d['errors']['adjusted'][0]:.2f} & {sw_d['errors']['adjusted'][1]:,.2f} & -- & {ex_d['errors']['adjusted'][0]:.2f} & {ex_d['errors']['adjusted'][1]:.2f} \\
Heuristic rule & {sw_d['hits']['rule']}/16 & -- & -- & {ex_d['hits']['rule']}/14 & -- & -- \\
\midrule
Lifetime ($\delta_s=0$, raw) & {sw_d['hits']['raw']}/16 & \TcsvtVal{{swRawMed}} & {sw_d['errors']['raw'][1]:.2f} & {ex_d['hits']['raw']}/14 & \TcsvtVal{{exRawMed}} & {ex_d['errors']['raw'][1]:.2f} \\
Lifetime (global~{diag['global_offset_mib']:.1f}) & {sw_d['hits']['global']}/16 & {sw_d['errors']['global'][0]:.2f} & {sw_d['errors']['global'][1]:.2f} & {ex_d['hits']['global']}/14 & {ex_d['errors']['global'][0]:.2f} & {ex_d['errors']['global'][1]:.2f} \\
\textbf{{Lifetime (frozen $\delta_s$)}} & \textbf{{{sw_d['hits']['frozen']}/16}} & \textbf{{{sw_d['errors']['frozen'][0]:.2f}}} & \textbf{{\TcsvtVal{{swCalMax}}}} & \textbf{{{ex_d['hits']['frozen']}/14}} & \textbf{{{ex_d['errors']['frozen'][0]:.2f}}} & \textbf{{{ex_d['errors']['frozen'][1]:.2f}}} \\
\bottomrule
\end{{tabular}}
\end{{table}}
""",
        encoding="utf-8",
    )
    paths.append(tab_abl)

    # tab3_c2_generalization.tex
    bl = ft["baselines"]
    c2_sb = c2["schedule_blind_ablation"]
    sb_ci = c2_sb["cal_wilson95"]
    cl_cal_t = ft["frozen_transfer_cluster_cal"]
    raw_ci = c2["raw_stage_wilson95"]
    cal_ci = c2["cal_stage_wilson95"]
    loco_ci = loco["loco_stage_wilson95"]
    c2_unseen = [r for r in c2["rows"] if not r["cell"].startswith("ctrl")]
    ge10 = [r for r in c2_unseen if r.get("cal_margin_mib", 0.0) >= 10.0]
    ge10_hits = sum(1 for r in ge10 if r["cal_pred_stage"] == r["measured_stage"])
    ge10_med = float(np.median([r["cal_abs_err_mib"] for r in ge10]))
    ge10_max = max(r["cal_abs_err_mib"] for r in ge10)
    flips = ft["controlled_schedule_flip_summary"]["rows"]
    flip_errs = [abs(f["cal_pred_mib"] - f["measured_peak_mib"]) for f in flips]
    flip_med = float(np.median(flip_errs))
    flip_max = max(flip_errs)
    # 95% Wilson CI for ge10
    z = 1.959963984540054
    p_ge10 = ge10_hits / len(ge10)
    den = 1 + z*z/len(ge10)
    c_ge10 = (p_ge10 + z*z/(2*len(ge10))) / den
    h_ge10 = z * math.sqrt((p_ge10*(1-p_ge10) + z*z/(4*len(ge10)))/len(ge10)) / den
    mb_rc = c2["margin_bins_raw_on_cal_bins"]
    stages = {r["measured_stage"] for r in c2_unseen}
    def balanced_accuracy(prediction_key):
        recalls = []
        for stage in stages:
            group = [r for r in c2_unseen if r["measured_stage"] == stage]
            recalls.append(sum(r[prediction_key] == stage for r in group) / len(group))
        return 100 * float(np.mean(recalls))
    ridge = audit["c3"]["anchor_regression"]["models"]["ridge"]["C2"]["stagewise_peak"]
    gamma = audit_c2["gamma_ablation"]["gamma_suppressed_j1"]["aware"]
    per_scale = audit_c2["per_scale"]
    tab3 = TAB_DIR / "tab3_c2_generalization.tex"
    tab3.write_text(
        rf"""\begin{{table}}[!t]
\centering
\caption{{Unseen-Clip Generalization on 72 Stratified Cells (24 Held-Out Clips) and Schedule Ablations.}}
\label{{tab:c2_generalization}}
\footnotesize
\setlength{{\tabcolsep}}{{1.5pt}}
\begin{{tabular}}{{@{{}}lrrr@{{}}}}
\toprule
Method / Cohort & Hits (95\% CI) & MedAE & MaxAE \\
\midrule
Majority class & {bl['majority_class']['stage_acc']} (31.0--53.2\%) & -- & -- \\
Heuristic rule & {bl['heuristic_stage_rule']['stage_acc']} (42.7--65.2\%) & -- & -- \\
Clip-245 lookup & {bl['clip_245_lookup']['stage_acc']} (41.4--63.9\%) & {bl['clip_245_lookup']['median_abs_err_mib']:.2f} & {bl['clip_245_lookup']['max_abs_err_mib']:.2f} \\
Anchor ridge & {ridge['stage_hits']}/{ridge['n']} & {ridge['median_abs_error_mib']:.2f} & {ridge['max_abs_error_mib']:,.2f} \\
$W{{+}}\kappa B{{+}}\text{{vis.}}{{+}}\delta$ (peak) & -- & {bl['weights_kv_visual_logits_offset']['median_abs_err_mib']:.2f} & {bl['weights_kv_visual_logits_offset']['max_abs_err_mib']:.2f} \\
\texttt{{FakeTensor}} (1-fwd) & -- & {bl['faketensor_single_forward']['median_abs_err_mib']:.2f} & {bl['faketensor_single_forward']['max_abs_err_mib']:,.2f} \\
End collapse (cal.) & {c2_sb['cal_stage_acc']} ({100*sb_ci[0]:.1f}--{100*sb_ci[1]:.1f}\%) & {audit_c2['gamma_ablation']['gamma_enabled']['blind_end']['medae_mib']:.2f} & {c2_sb['cal_max_abs_err_mib']:.2f} \\
\midrule
Ours (raw, $\delta_s{{=}}0$) & {c2['raw_stage_acc']} ({100*raw_ci[0]:.1f}--{100*raw_ci[1]:.1f}\%) & {c2['raw_median_abs_err_mib']:.2f} & {c2['raw_max_abs_err_mib']:.2f} \\
\textbf{{Ours (frozen cal.)}} & \textbf{{{c2['cal_stage_acc']}}} ({100*cal_ci[0]:.1f}--{100*cal_ci[1]:.1f}\%) & \textbf{{{c2['cal_median_abs_err_mib']:.2f}}} & \textbf{{{c2['cal_max_abs_err_mib']:.2f}}} \\
\quad 0.5B & {per_scale['0.5b']['hits']}/{per_scale['0.5b']['n']} & {per_scale['0.5b']['medae_mib']:.2f} & {per_scale['0.5b']['maxae_mib']:.2f} \\
\quad 7B & {per_scale['7b']['hits']}/{per_scale['7b']['n']} & {per_scale['7b']['medae_mib']:.2f} & {per_scale['7b']['maxae_mib']:.2f} \\
Ours ($\Gamma{{=}}0$ if $J{{=}}1$) & {gamma['hits']}/{gamma['n']} & {gamma['medae_mib']:.2f} & {gamma['maxae_mib']:.2f} \\
Ours (equal-clip) & {100*cl_cal_t['mean_clip_stage_acc']:.2f}\% (79.17--93.75\%) & {cl_cal_t['median_clip_err_mib']:.2f} & -- \\
Ours ($\ge 10$~MiB) & {ge10_hits}/{len(ge10)} ({100*max(0,c_ge10-h_ge10):.1f}--{100*min(1,c_ge10+h_ge10):.1f}\%) & {ge10_med:.2f} & {ge10_max:.2f} \\
Ours (LOCO, within) & {loco['loco_stage_acc']} ({100*loco_ci[0]:.1f}--{100*loco_ci[1]:.1f}\%) & {loco['loco_median_abs_err_mib']:.2f} & {loco['loco_max_abs_err_mib']:.2f} \\
Ours (LOCO, 7B/all) & 16/16 (80.6--100\%) & {loco['per_cohort']['7b/all']['loco_median_abs_err_mib']:.2f} & {loco['per_cohort']['7b/all']['loco_max_abs_err_mib']:.2f} \\
\midrule
2 switches (4 endpts) & 4/4 (raw \& cal.) & {flip_med:.2f} & {flip_max:.2f} \\
\midrule
\multicolumn{{4}}{{@{{}}p{{0.96\columnwidth}}@{{}}}}{{\footnotesize Errors in MiB. Three-class balanced acc. (mean recall): raw {balanced_accuracy('raw_pred_stage'):.1f}\%, cal. {balanced_accuracy('cal_pred_stage'):.1f}\%. Equal-clip CI uses duration-stratified bootstrap. The 10~MiB cutoff is exploratory; ridge and $\Gamma$ diagnostics are in Supplementary Tables~XX and XVIII.}} \\
\bottomrule
\end{{tabular}}
\end{{table}}
""",
        encoding="utf-8",
    )
    paths.append(tab3)

    # tab4_c3_oom_summary.tex
    seen_c3 = {}
    for r in c3["rows"]:
        k = (r["target_capacity_gib"], r["cell"], r["allocator_conf"])
        if k not in seen_c3:
            seen_c3[k] = r
    order_c3 = [
        (16, "245-7b-f16-kv784-all", "784 / all"),
        (16, "245-7b-f16-kv2000-all", "2,000 / all"),
        (16, "245-7b-f16-kv3000-all", "3,000 / all"),
        (16, "245-7b-f16-kv3500-all", "3,500 / all"),
        (16, "245-7b-f16-kv4000-all", "4,000 / all"),
        (16, "245-7b-f16-kv784-native", "784 / native"),
        (24, "245-7b-f16-kv32000-all", "32,000 / all"),
        (24, "245-7b-f16-kv45000-all", "45,000 / all"),
        (24, "245-7b-f16-kv48000-all", "48,000 / all"),
        (24, "245-7b-f16-kv50000-all", "50,000 / all"),
        (24, "245-7b-f16-kv50000-native", "50,000 / native"),
    ]
    c3_lines = []
    for gib, cell_name, lbl in order_c3:
        d = seen_c3[(gib, cell_name, "default")]
        e = seen_c3[(gib, cell_name, "expandable_segments:True")]
        coh = d["cohort"].replace("FRAG-", "ALLOC-") + ("*" if d.get("in_abstain_res_above_cap") else "")
        d_st = f"OK ({d['peak_reserved_mib']:,.0f})" if d["status"] == "ok" else f"OOM (\\texttt{{{tex_escape(str(d['stage_at_oom']))}}}, {d['peak_reserved_mib']:,.0f}$^\\dagger$)"
        e_st = f"OK ({e['peak_reserved_mib']:,.0f})" if e["status"] == "ok" else f"OOM (\\texttt{{{tex_escape(str(e['stage_at_oom']))}}}, {e['peak_reserved_mib']:,.0f}$^\\dagger$)"
        pool_fit = "$\\le$Pool" if e["peak_reserved_mib"] <= e["target_pool_cap_mib"] and e["status"] == "ok" else "$>$Pool"
        ctx_fit = "$\\le$Usable" if e["peak_reserved_mib"] <= e["effective_usable_cap_mib"] and e["status"] == "ok" else "$>$Usable"
        c3_lines.append(
            f"{gib}~GiB & {lbl} & \\texttt{{{coh}}} & {d['cal_peak_mib']:,.1f} & {d_st} & {e_st} ({e['reserved_to_alloc']:.3f}$\\times$) & {'OOM' if e['status'] != 'ok' else pool_fit} / {'--' if e['status'] != 'ok' else ctx_fit} \\\\"
        )
    tab4 = TAB_DIR / "tab4_c3_oom_summary.tex"
    tab4.write_text(
        r"""\begin{table*}[!t]
\centering
\caption{Controlled Capacity-Boundary Trials (Stage~C3, 7B, $F{=}16$, Clip~245): All 11 Distinct Configurations (17 Matched Pairs).}
\label{tab:c3_oom}
\scriptsize
\setlength{\tabcolsep}{2.2pt}
\begin{tabular}{@{}lllrlrl@{}}
\toprule
Target Cap & $B$ / Arm & Cohort & Cal.\ Pred.\ (MiB) & Default Allocator (Stage, Res.) & \texttt{expandable\_segments} (Res., $r/a$) & Pool vs.\ Usable \\
\midrule
"""
        + "\n".join(c3_lines)
        + r"""
\midrule
\multicolumn{7}{@{}p{0.96\textwidth}@{}}{\footnotesize 17 pairs over 11 configs (34 runs, 6 configs---\texttt{784, 2K, 3K, 3.5K, 4K, 50K-all}---had 0.00~MiB repeat difference): 1 \texttt{BOTH-OK} (\texttt{kv32000-all}), 8 \texttt{ALLOC-RESCUE} across 5 distinct allocator-sensitive configs (\texttt{784/2K/45K/48K/50K-all}; two starred configurations represent all 4/4 author-designated \texttt{abstain\_reserved\_above\_cap} pairs), 2 \texttt{NEAR-CAP-OOM} (\texttt{kv3000-all}), and 6 \texttt{EXCEEDS} (12/12 runs OOM). $^\dagger$Censored OOM reserves, required peak unknown. Allocator notes: 4K expandable reserve of 16,386~MiB reflects 2~MiB rounding and standalone allowance excludes 257.12~MiB of context.} \\
\bottomrule
\end{tabular}
\end{table*}
""",
        encoding="utf-8",
    )
    paths.append(tab4)

    # tab5_c1_c4_transfer.tex
    c1_s = c1["summary"]
    c4_s = c4["summary"]
    c1_ph = c1["post_hoc_457_lifecycle_diff"]
    c4_ph = c4["post_hoc_457_lifecycle_diff"]
    tab5 = TAB_DIR / "tab5_c1_c4_transfer.tex"
    tab5.write_text(
        rf"""\begin{{table*}}[t]
\centering
\caption{{Runtime (C1) and Cross-Architecture (C4) Transfer to \texttt{{transformers 4.57.1}}: Original and Retrospective Lifecycle Equations.}}
\label{{tab:c1_c4}}
\scriptsize
\setlength{{\tabcolsep}}{{2.0pt}}
\begin{{tabular*}}{{0.96\textwidth}}{{@{{\extracolsep{{\fill}}}}llrrr@{{}}}}
\toprule
Suite & Protocol & Stage Acc. & MedAE & MaxAE \\
\midrule
C1: OV (10) & Auth.-Desig.\ 4.45 Raw & {c1_s['raw_stage_acc']} & {c1_s['raw_median_abs_err_mib']:.2f} & {c1_s['raw_max_abs_err_mib']:,.2f} \\
C1: OV (10) & Auth.-Desig.\ 4.45 Cal. & {c1_s['cal_stage_acc']} & {c1_s['cal_median_abs_err_mib']:.2f} & {c1_s['cal_max_abs_err_mib']:,.2f} \\
\textbf{{C1: OV (10)}} & \textbf{{Retrosp.\ 4.57.1 Diff}} & \textbf{{{c1_ph['stage_acc']}}} & \textbf{{{c1_ph['median_abs_err_mib']:.2f}}} & {c1_ph['max_abs_err_mib']:.2f} \\
\midrule
C4: IV3 (16) & Auth.-Desig.\ Zero-Cal & {c4_s['raw_stage_acc']} & {c4_s['raw_median_abs_err_mib']:.2f} & {c4_s['raw_max_abs_err_mib']:,.2f} \\
\textbf{{C4: IV3 (16)}} & \textbf{{Retrosp.\ 4.57.1 Diff}} & \textbf{{{c4_ph['stage_acc']}}} & \textbf{{{c4_ph['median_abs_err_mib']:.2f}}} & {c4_ph['max_abs_err_mib']:.2f} \\
\midrule
\multicolumn{{5}}{{@{{}}p{{0.96\textwidth}}@{{}}}}{{\footnotesize Errors in MiB. Retrospective \texttt{{4.57.1}} rescoring includes dynamic RoPE ($18qd_h/4qd_h$), $-4Vn$ (FP32 logit cast in CP), and $-\kappa c$/$-2\kappa c$ (tuple duplication superseded by \texttt{{DynamicCache}}). Remaining 16K/50K CP underpredictions (131.1--696.6~MiB) are closed post hoc by three-mask attention coexistence (Table XI; Supplementary Table~XLIII).}} \\
\bottomrule
\end{{tabular*}}
\end{{table*}}
""",
        encoding="utf-8",
    )
    paths.append(tab5)

    # -----------------------------------------------------------------------
    # Supplementary Extended Tables
    # -----------------------------------------------------------------------
    # supp_tab_c2_72cells.tex
    supp_c2 = SUPP_DIR / "supp_tab_c2_72cells.tex"
    c2_unseen_rows = [r for r in c2["rows"] if not r["cell"].startswith("ctrl")]
    stages_short = {"chunk_prefill": "CP", "vision_tower": "VT", "qa_decode": "QD",
                    "compression": "Comp", "projector_pool": "PP", "qa_prefill": "QP"}
    gamma_zero = round2["c2"]["gamma_modes"]["gamma_zero"]
    c2_lines = []
    for r in c2_unseen_rows:
        cell = r["cell"]
        truth = round2["c2"]["ledger"][cell]
        pred = gamma_zero["cell_scores"][cell]["cal"]
        assert pred["signed_error_mib"] == pred["peak_mib"] - truth["measured_peak_mib"]
        sat = "Y" if r.get("is_saturated") else "N"
        c2_lines.append(
            f"\\texttt{{{tex_escape(cell)}}} & {sat} & {truth['measured_peak_mib']:,.2f} & {stages_short[truth['measured_stage']]} & "
            f"{pred['peak_mib']:,.2f} & {stages_short[pred['winner']]} & {abs(pred['signed_error_mib']):.2f} & "
            f"${pred['signed_error_mib']:+.2f}$ & {pred['margin_mib']:.2f} \\\\"
        )
    c2_header = r"Cell & Sat. & Meas. (MiB) & Meas. stage & Cal. (MiB) & Cal. stage & $|\text{Err}|$ & Pred. $-$ Meas. & $\Delta_{1,2}$" + r" \\" + "\n"
    assert len(c2_lines) == 72
    supp_c2.write_text(
        "% Extended C2 72-cell unseen-clip ledger (Supplementary Material)\n"
        "{\\scriptsize\\setlength{\\tabcolsep}{3.2pt}\n"
        "\\begin{longtable}{@{}lcrlrlrrr@{}}\n"
        "\\caption{Complete C2 Unseen-Clip Generalization Ledger (72 Cells Across 24 Held-Out Clips; Primary $\\Gamma=0$, Frozen Offsets). Signed Errors Underpredict 55/72 Overall and 16/16 at 7B.\\label{tab:supp_c2_72}}\\\\\n"
        "\\toprule\n" + c2_header + "\\midrule\n\\endfirsthead\n"
        "\\multicolumn{9}{c}{\\scshape\\footnotesize Table \\thetable{} (continued) --- Complete C2 Unseen-Clip Generalization Ledger} \\\\\n"
        "\\toprule\n" + c2_header + "\\midrule\n\\endhead\n"
        + "\n".join(c2_lines)
        + "\n\\bottomrule\n\\end{longtable}}\n",
        encoding="utf-8",
    )
    paths.append(supp_c2)

    # supp_tab_c3_34runs.tex
    supp_c3 = SUPP_DIR / "supp_tab_c3_34runs.tex"
    c3_all_lines = []
    for r in c3["rows"]:
        coh = r["cohort"].replace("FRAG-", "ALLOC-") + ("*" if r.get("in_abstain_res_above_cap") else "")
        alloc_lbl = "expandable" if r["allocator_conf"].startswith("expandable") else "default"
        c3_all_lines.append(
            f"\\texttt{{{tex_escape(r['run_id'])}}} & {r['target_capacity_gib']}G & \\texttt{{{coh}}} & \\texttt{{{alloc_lbl}}} & {r['status'].upper()} & \\texttt{{{tex_escape(str(r['stage_at_oom'] or '--'))}}} & {r['peak_allocated_mib']:,.2f} & {r['peak_reserved_mib']:,.0f} & {r['reserved_to_alloc']:.3f} \\\\"
        )
    supp_c3.write_text(
        "% Extended C3 34-run OOM & Allocator ledger (Supplementary Material)\n"
        "\\begin{table}[H]\n\\centering\n\\caption{Complete 34-Run Stage~C3 OOM and Allocator Trial Matrix (17 Matched Allocator Pairs; 6 Repeated Configs; \\capcode{expandable} = \\capcode{expandable\\_segments:True}; * Marks Author-Designated 4/4 Abstain Subset). Nine Expandable Passes Across Six Distinct Configs ($r/a \\in [1.006,1.011]$).}\n\\label{tab:supp_c3_34}\n\\scriptsize\n"
        "\\setlength{\\tabcolsep}{2.0pt}\n"
        "\\begin{tabular}{@{}lcllllrrr@{}}\n\\toprule\nRun ID & Cap & Cohort & Allocator & Status & Stage at OOM & Alloc. (MiB) & Res. (MiB) & $r/a$ \\\\\n\\midrule\n"
        + "\n".join(c3_all_lines)
        + "\n\\midrule\n\\multicolumn{9}{@{}p{0.96\\textwidth}@{}}{\\footnotesize Signed errors (\\text{Pred.}$-$\\text{Meas.}) across all 10 completed runs: \\texttt{784/2K-all exp} $+11.74$~MiB (r1/r2), \\texttt{32K-all def} $-31.21$~MiB, \\texttt{32K-all exp} $+26.59$~MiB ($57.80$~MiB lower peak than \\texttt{def}), \\texttt{45K/48K-all exp} $+26.74$~MiB, \\texttt{50K-all exp} $+26.75$~MiB (r1/r2).}\\\\\n\\bottomrule\n\\end{tabular}\n\\end{table}\n",
        encoding="utf-8",
    )
    paths.append(supp_c3)

    # supp_tab_c1_c4_cells.tex
    supp_c14 = SUPP_DIR / "supp_tab_c1_c4_cells.tex"
    st_abbr_c14 = {"chunk_prefill": "CP", "vision_tower": "VT", "qa_decode": "QD",
                   "compression": "Comp", "projector_pool": "PP", "qa_prefill": "QP"}
    c14_lines = []
    c14_ledger = round2["g4"]["table_xiv_predicted_minus_measured"]["rows"]
    assert len(c14_ledger) == 26
    for r in c14_ledger:
        pred = max(r["full_precision_adjusted_stages_mib"].values())
        peak_res = pred - r["meas_peak_mib"]
        cp_res = r["full_precision_residual_pred_minus_attr_mib"]["chunk_prefill"]
        qd_res = r["full_precision_residual_pred_minus_attr_mib"]["qa_decode"]
        c14_lines.append(
            f"{r['group'].upper()} & \\texttt{{{tex_escape(r['cell'])}}} & {r['meas_peak_mib']:,.2f} & {st_abbr_c14[r['meas_stage']]} & "
            f"{r['author_designated_peak_display_mib']:,.2f} & {st_abbr_c14[r['author_designated_stage']]} & {pred:,.2f} & "
            f"{st_abbr_c14[r['retrospective_stage_display']]} & ${peak_res:+.2f}$ & ${cp_res:+.2f}$ & ${qd_res:+.2f}$ \\\\"
        )
    supp_c14.write_text(
        "% Complete C1 (10 cells) + C4 (16 cells) ledger, Predicted minus Measured\n"
        "\\begin{table}[H]\n\\centering\n"
        "\\caption{Complete C1 and C4 Per-Cell Measurements and Author-Designated vs.\\ Retrospective Zero-Parameter \\capcode{4.57.1} Lifecycle Rescoring. CP/Peak Res. $= \\text{Retrosp. pred.}-\\text{lean meas.}$ (winning-stage peak; CP only if it wins). CP Stage and QD Res. $= \\text{Retrosp. stage pred.}-\\text{attr. stage meas.}$; all errors in MiB.}\n"
        "\\label{tab:supp_c1_c4_26}\n\\scriptsize\n"
        "\\setlength{\\tabcolsep}{3.0pt}\n\\begin{tabular}{@{}llrlrlrlrrr@{}}\n"
        "\\toprule\nSuite & Cell & Meas. & Stage & Auth.-D. & Auth. Stage & Retrosp. & Adj. Stage & CP/Peak Res. & CP Stage & QD Res. \\\\\n\\midrule\n"
        + "\n".join(c14_lines)
        + "\n\\bottomrule\n\\end{tabular}\n\\end{table}\n",
        encoding="utf-8",
    )
    paths.append(supp_c14)

    # supp_tab_cos_cached.tex
    supp_cos = SUPP_DIR / "supp_tab_cos_cached.tex"
    frozen = ledgers["frozen_guard"]
    cos_lines = [rf"\texttt{{{tex_escape(frozen['cell'])}}} (frozen) & -- & -- & -- & -- & -- & -- & ok \\"]
    for fc in c2["cos_cached_forensics"]:
        fm = fc["first_mismatch"]
        cos_lines.append(
            f"\\texttt{{{tex_escape(fc['job_id'])}}} & {fc['mismatch_count']} & {fm['layer']} & {fm['differing_bytes']:,} & {fm['first_diff_coord']} & {fm['abs_diff']:.11f} & {fm['dtype']} & {fc['retry_attempt2_status']} \\\\"
        )
    supp_cos.write_text(
        "% Live cos_cached 1-ULP guard forensics (Supplementary Material)\n"
        "\\begin{table}[H]\n\\centering\n\\caption{Fail-Closed \\capcode{cos\\_cached} Guard Forensics Across the Frozen Session (1) and Stage~C2 (3 of 152 Workers, Attempt~1). The Frozen Guard Log Has No Layer/Byte/ULP Forensics; One-ULP Evidence Rests on Three C2 Events. Under the C2 Attempt-1 Rate, $P(20/20\\ \\mathrm{pass})=(149/152)^{20}\\approx0.67$. Two Further Part~3 Guards Appear in Section~S5.}\n\\label{tab:supp_cos_cached}\n\\scriptsize\n"
        "\\setlength{\\tabcolsep}{2.5pt}\n\\begin{tabular}{@{}lrrrrlrl@{}}\n\\toprule\nWorker & Mismatch layers & First layer & Diff bytes & First Coord & $|\\Delta|$ (1-ULP) & Dtype & Retry \\\\\n\\midrule\n"
        + "\n".join(cos_lines)
        + "\n\\bottomrule\n\\end{tabular}\n\\end{table}\n",
        encoding="utf-8",
    )
    paths.append(supp_cos)

    # -----------------------------------------------------------------------
    # New Part 2 Main Tables: tab_related_work & tab_controls_timing
    # -----------------------------------------------------------------------
    tab_rw = TAB_DIR / "tab_related_work.tex"
    tab_rw.write_text(
        r"""\begin{table*}[!t]
\centering
\caption{Comparison of Memory Estimators, Planners, Serving Profilers, Tracing, and Streaming Video-Language Systems.}
\label{tab:related_work}
\scriptsize
\setlength{\tabcolsep}{1.4pt}
\begin{tabular}{@{}llllll@{}}
\toprule
Work / Baseline & Scope & Peak / Planning & MedAE (MiB) & Warm CPU & Stage \& Parity \\
\midrule
DNNMem, LLMem, xMem~\cite{gao2020dnnmem,kim2024llmem,shi2025xmem} & Static train/tune & Graph/CPU estimate & -- & -- & -- \\
Checkmate, Rockmate~\cite{jain2020checkmate,zhao2023rockmate} & Rematerialization & Fixed-graph plan & -- & -- & -- \\
FlexGen, VLMOpt~\cite{sheng2023flexgen,ukarande2026vlmopt} & Tiering/client & Profiled plan & -- & -- & -- \\
vLLM~\cite{kwon2023pagedattention} & Serving engine & Cache-pool sizing & -- & -- & -- \\
\texttt{FakeTensorMode}~\cite{ansel2024pytorch2} & Schedule trace & Operator shapes & 45.29 / 132.72 & 91.85~s & 86/102; 73/102 \\
Flash-VStream, StreamingTOM, HERMES~\cite{zhang2025flashvstream,chen2026streamingtom,zhang2026hermes} & Streaming VLLMs & Whole-run peak only & -- & -- & Cache compression \\
\textbf{This work} & FIFO streaming & FIFO, RoPE, dynamic cache & 50.11 / 9.03 & 0.28~ms & Six stages; parity \\
\bottomrule
\end{tabular}
\par\footnotesize Tracing and lifecycle MedAE, warm CPU median and stage hits (raw/calibrated) use pinned 4.45.0.dev0. Lifecycle exact parity: 100 checks + 10 deterministic comparisons ($\times$12).
\end{table*}
""",
        encoding="utf-8",
    )
    paths.append(tab_rw)

    g0l = b["gate0_logits"]
    lat_t = b["latency_tower"]
    lat_h = b["latency_host"]
    sa_pool = b["session_a"]["latency"]["pooled"]
    sa_ord = b["session_a"]["latency"]["orders"]
    s_nf_ttft = sa_ord["0.5b/native-first/visual"]["stream_ttft_ms"]["delta_ci"][0]
    s_sf_ttft = sa_ord["0.5b/all-first/visual"]["stream_ttft_ms"]["delta_ci"][0]
    l_nf_ttft = sa_ord["7b/native-first/visual"]["stream_ttft_ms"]["delta_ci"][0]
    l_sf_ttft = sa_ord["7b/all-first/visual"]["stream_ttft_ms"]["delta_ci"][0]
    l_nf_qa = sa_ord["7b/native-first/visual"]["qa_ttft_ms"]["delta_ci"][0]
    l_sf_qa = sa_ord["7b/all-first/visual"]["qa_ttft_ms"]["delta_ci"][0]
    l_nf_fps = sa_ord["7b/native-first/replay"]["frames_s"]["delta_ci"][0]
    l_sf_fps = sa_ord["7b/all-first/replay"]["frames_s"]["delta_ci"][0]
    tab_ct = TAB_DIR / "tab_controls_timing.tex"
    tab_ct.write_text(
        rf"""\begin{{table*}}[!t]
\centering
\caption{{Supporting 16~GiB Guarded Controls (Upper) and 32~GiB Alternating-Order Timing Summary (Lower).}}
\label{{tab:controls_timing}}
\scriptsize
\setlength{{\tabcolsep}}{{1.5pt}}
\begin{{tabular}}{{@{{}}llrrl@{{}}}}
\toprule
Cohort / Contrast & Scope / Order & $\Delta$ / Metric & Delta / Medians & 95\% CI / Raw Pairs / $p$ \\
\midrule
\texttt{{split8}} vs.\ \texttt{{base16}} & 5 clips (242 fwds) & $-1{{,}}338.72$~MiB & $8.361$~s prefill & Slows prefill ($+0.509$~s, $5/5$ parity) \\
\texttt{{logits16}} vs.\ \texttt{{base16}} & 5 clips (128 fwds) & $-1{{,}}875.84$~MiB & $6.501$~s prefill & $-17.20\%$ prefill ($-537.12$ vs.\ \texttt{{split8}}, $25/25$) \\
Capture vs.\ \texttt{{logits16}} & 6 clips (\texttt{{BIT\_EXACT}}) & $-615.09$~MiB & $-620$~MiB res. & $6/6$ exact answer \& cache parity \\
CUDA tower capture & $n{{=}}3$ Base./Cap.-first & Tower (ms) & $+0.47$ / $+0.07$ & Raw $[-0.24, +0.47, +2.93]$ / $[-0.38, +0.07, +0.10]$ \\
Lean TTFT capture & $n{{=}}6$ Base./Cap.-first & Lean TTFT (ms) & $+44.97$ / $+52.29$ & 95\% CI $[-425.5, +229.3]$ / $[-154.3, +120.8]$ \\
\midrule
0.5B Stack vs.\ Nat. & Clip~453 (4K, N/S-first) & Stream TTFT & ${s_nf_ttft:+.2f}$ / ${s_sf_ttft:+.2f}$~ms & Wilcoxon $p{{=}}{sa_pool['0.5b']['stream_ttft_ms']['wilcoxon_p']:.4f}$ (N-first CI $[-83.86,+12.65]$) \\
7B Stack vs.\ Nat. & Clip~453 (4K, N/S-first) & Stream TTFT & ${l_nf_ttft:+.2f}$ / ${l_sf_ttft:+.2f}$~ms & Wilcoxon $p{{=}}{sa_pool['7b']['stream_ttft_ms']['wilcoxon_p']:.4f}$ (both orders pass) \\
7B QA / Throughput & Clip~453 (4K, N/S-first) & QA / fps & ${l_nf_qa:+.3f}$ / ${l_sf_qa:+.3f}$;\; ${l_nf_fps:+.3f}$ / ${l_sf_fps:+.3f}$ & QA $p{{=}}{sa_pool['7b']['qa_ttft_ms']['wilcoxon_p']:.4f}$; fps $+3\%$ ($p{{=}}{sa_pool['7b']['frames_s']['wilcoxon_p']:.4f}$) \\
7B follow-up & Clips 245/408/227 ($n{{=}}18$) & TTFT / fps & $\GPUClosureTTFT$~ms / $\GPUClosureFPS$ & $p{{=}}\GPUClosureTTFTP/\GPUClosureFPSP$; QA $p{{=}}\GPUClosureQATTFTP$; 18/18 parity \\
\midrule
\multicolumn{{5}}{{@{{}}p{{0.96\textwidth}}@{{}}}}{{\footnotesize Clip 453 uses median paired-question differences ($n{{=}}6$/order). Follow-up uses differences of arm medians ($n{{=}}18$ pairs). Both report exact two-sided Wilcoxon $p$. Upper CUDA tower deltas span $-0.38$ to $+2.93$~ms across individual pairs.}} \\
\bottomrule
\end{{tabular}}
\end{{table*}}
""",
        encoding="utf-8",
    )
    paths.append(tab_ct)

    # -----------------------------------------------------------------------
    # New Part 3 Extended Supplementary Tables (ALL captions ABOVE headers!)
    # -----------------------------------------------------------------------
    base_lock = json.loads((REPO_ROOT / "paper/numbers_lock.json").read_text(encoding="utf-8"))
    b_src = base_lock["sources"]
    cal_offs = b["merged"]["calibration_offsets_mib"]
    diag_b = b["diagnostics"]
    prov = lock["provenance"]
    hw_c3 = prov["gpu_provenance_c3"]
    hw_pb = b["session_a"]["hardware"]
    archive_rows = [
        ("run.zip", "32G parent (Clip 453 cal/anchor, partial 245, probe)", b_src["parent"]["sha256"]),
        ("completion_run.zip", "32G completion (7B/50K retry, 100/100 4K parity)", b_src["completion"]["sha256"]),
        ("path_b_32g_run.zip", "32G Path B (14 schedule cells + 120 timing pairs)", b_src["session_a"]["sha256"] if "session_a" in b_src else "1dee2f08bfb2ba783f6c571ecab01e5915f9b78fcd42ec39048a46212fd42956"),
        ("fifo784-logits-control-5c50piec.zip", "16G control: split8 vs logits16 vs baseline16 (5 clips)", b_src["gate0_logits"]["sha256"]),
        ("siglip-gate0-memory-r05m6y_v.zip", "16G control: encoder capture vs logits (6 clips)", b_src["gate0_capture"]["sha256"]),
        ("siglip-host-453-2rmfqlbt.zip", "16G control: alternating lean TTFT capture (12 pairs)", b_src["latency_host"]["sha256"]),
        ("siglip-latency-453-ahz5re_0.zip", "16G control: alternating CUDA tower capture (n=3/order)", b_src["latency_tower"]["sha256"]),
        ("streamingbench-gate1-4080-20261206T131226569754Z.zip", "StreamingBench 784-slot 60-focal diagnostic", b_src["gate1"]["sha256"]),
        ("HERMES_AutoDL_five_stage_evidence.zip", "StreamingBench 498-video / 2,495-QA prediction CSVs", b_src["prediction_csvs"]["sha256"]),
        ("path_c1_modern_rope.zip", "Path C1: OV 0.5B/7B on transformers==4.57.1 (20 workers)", prov["archive_sha256"]["c1"]),
        ("path_c2_untargeted.zip", "Path C2: 72 unseen + 4 flips + LOCO (152 workers)", prov["archive_sha256"]["c2"]),
        ("path_c3_oom.zip", "Path C3: 16/24 GiB OOM & expandable_segments (34 runs)", prov["archive_sha256"]["c3"]),
        ("path_c4_internvl.zip", "Path C4: InternVL3-1B/8B-hf on 4.57.1 (32 workers)", prov["archive_sha256"]["c4"]),
        ("hermes-path-c-v3-run.ipynb", "Executed AutoDL Path C notebook matching C1--C4", "05755d2e341f1aa3281ec07d5aa22b6d7540c4803b09a757facd557093c146a5"),
    ]
    supp_s2 = SUPP_DIR / "supp_tab_s2_provenance.tex"
    arch_lines = [
        f"\\texttt{{{tex_escape(fn).replace('-', '-\\allowbreak ').replace('\\_', '\\_\\allowbreak ')}}} & {tex_escape(desc)} & \\texttt{{\\scriptsize {sha[:32]}\\allowbreak {sha[32:]}}} \\\\"
        for fn, desc, sha in archive_rows
    ]
    snapshot_rows = []
    for model in ("1b", "8b"):
        record = ledgers["prefix_and_snapshot"]["g4_revisions_and_config_sha256"][model][0]
        digest = record["config_sha256"]
        snapshot_rows.append(rf"IV3 G4 {model.upper()} & Snapshot / config & \texttt{{{record['revision'][:20]}\allowbreak {record['revision'][20:]}}}; \texttt{{{digest[:32]}\allowbreak {digest[32:]}}} \\")
    anchor_rows = []
    for arm, label in zip(ledgers["anchor"]["arms"],
            ("native", "logits16", "logits16+capture", "logits16+shared_rope", "all")):
        residuals = arm["residuals_mib"]
        stage_order = ("vision_tower", "projector_pool", "chunk_prefill", "compression", "qa_prefill", "qa_decode")
        values = ", ".join(f"{residuals[stage]:.2f}" for stage in stage_order)
        anchor_rows.append(rf" & \texttt{{{tex_escape(label)}}} & [{values}] \\")
    supp_s2.write_text(
        "% Section S2 complete hardware, smoke/pilot, offsets, revisions & 14 SHA-256 ledger\n"
        "\\begin{table*}[!t]\n\\centering\n"
        "\\caption{Complete Hardware, Two-Driver Provenance, Smoke/Pilot Gates, Checkpoints, Frozen Offsets, and 13 Frozen Archives + One Notebook SHA-256 Digests.}\n"
        "\\label{tab:supp_s2_prov}\n\\scriptsize\\setlength{\\tabcolsep}{1.8pt}\n"
        "\\begin{tabular}{@{}L{2.05in}L{1.75in}L{3.10in}@{}}\n\\toprule\nItem / Archive & Scope / Hardware & Verified Value / SHA-256 Digest \\\\\n\\midrule\n"
        f"Host GPU (32 GiB cloud SKU) & {hw_c3['product_name']} ({hw_c3['product_architecture']}); modified-VRAM, non-retail (retail 16 GiB) & VBIOS \\texttt{{{hw_c3['vbios_version']}}}, PCI \\texttt{{{hw_c3['pci_device_id']}/{hw_c3['pci_subsystem_id']}}}, FB \\texttt{{32,760 MiB}} \\\\\n"
        f"Drivers \\& Visible PyTorch & Parent/Path~C ({hw_c3['driver_version']}); Path~B ({hw_pb['driver'][0]}) & \\texttt{{32,230.81}} MiB ({hw_c3['driver_version']}, CUDA {hw_c3['cuda_version']}/12.8); \\texttt{{32,280.31}} MiB ({hw_pb['driver'][0]}) \\\\\n"
        "Driver FB minus visible & 595.71.05 / 620.73.04 & 529.19 / 479.69~MiB (second uses common 32,760~MiB SKU reference); CUDA context init 257.12~MiB, so $C_{\\mathrm{usable}}$ is an optimistic upper bound. \\\\n"
        f"Supporting 16G Control & Operator-reported RTX~4080~SUPER & \\texttt{{split8}}, \\texttt{{logits16}}, capture, tower/lean TTFT (not nvidia-smi verified) \\\\\n"
        f"Runtimes & Pinned (\\texttt{{gate0}}) vs.\\ Modern & \\texttt{{torch 2.10.0+cu128}}, \\texttt{{4.45.0.dev0}} (\\texttt{{66bc4def9505fa7c7fe4\\allowbreak aa7a248c34a026bb552b}}; pinned CPU receipt) vs.\\ \\texttt{{4.57.1}}, \\texttt{{torchvision 0.25.0}} \\\\\n"
        "OV Revisions & Hugging Face Checkpoints & \\texttt{llava-onevision-qwen2-0.5b-ov-hf} (\\texttt{{\\scriptsize 74dd0bf867a4cda7950c17663794267c60cf4b40}}); \\texttt{-7b-ov-hf} (\\texttt{{\\scriptsize 0d50680527681998e456c7b78950205bedd8a068}}) \\\\\n"
        "IV3 C4 Revisions & Historical archive & Separate resolved snapshot and config digest unavailable; deduplicated weights 1,876,386,176 (1B) / 15,888,747,776 (8B) bytes, \\texttt{bfloat16}, SDPA. \\\\\n"
        "IV3 resident byte identity & Tables I / III & $I_{\\mathrm{rot}}=2d_h$ = 128 / 256 B; excluded in analytical $W$, included in the raw deduplicated resident count above. \\\\n"
        + "\n".join(snapshot_rows) + "\n"
        +         f"Frozen Offsets (MiB) & Clip 453 (0.5B, $F{{=}}16$, $B{{=}}784$) & VT {cal_offs['vision_tower']:.2f}, PP {cal_offs['projector_pool']:.2f}, CP {cal_offs['chunk_prefill']:.2f}, Comp {cal_offs['compression']:.2f}, QP {cal_offs['qa_prefill']:.2f}, QD {cal_offs['qa_decode']:.2f}, Naive {cal_offs['naive']:.2f}; Global {diag_b['global_offset_mib']:.2f} (median of 30 stage-arm residuals; median of 6 stage medians is 37.525) \\\\\n"
        "Clip-453 30 Residuals & Order: VT, PP, CP, Comp, QP, QD & Archive keys \\texttt{capture}, \\texttt{share\\_rope} label the corresponding cumulative logits16 arms below. \\\\\n"
        + "\n".join(anchor_rows) + "\n"
        + "Anchor saving & Order-dependent share & $100(4750.68115234375-2876.3681640625)$ divided by $(4750.68115234375-2067.29638671875)$ = 69.8\\% of native-to-all reduction. \\\\\n"
        +         "C3 OOM Smoke Test & 2,048~MiB allocator pool limit & \\texttt{default}: OOM @ 1,792.0 alloc / 1,792.0 res.; \\texttt{expandable}: OOM @ 1,792.0 alloc / 1,800.0 res. (pool cap is separate from CUDA context; a hypothetical 2,048~MiB standalone GPU would have 1,790.88~MiB estimated usable after 257.12~MiB ctx) \\\\\n"
        "Path~C 7B Pilot & Cell \\texttt{245-7b-f16-kv16000-all} & Decode 61.6~s, replay 40.6~s; 18,309.04~MiB alloc / 19,190.00~MiB res. \\\\\n"
        "\\midrule\n"
        + "\n".join(arch_lines)
        + "\n\\bottomrule\n\\end{tabular}\n"
        "\\par\\smallskip\\begin{minipage}{0.98\\textwidth}\\footnotesize "
        "Raw per-run worker JSONs and metadata reside in the 13 historical SHA-256 archives (plus one notebook), "
        "five Part~3 archives, and \\texttt{path\\_d\\_g5\\_gpu\\_closure.zip} (Section~S6), while consolidated per-configuration ledgers appear in Sections~S3--S6."
        "\\end{minipage}\n\\end{table*}\n",
        encoding="utf-8",
    )
    paths.append(supp_s2)

    # supp_tab_s3_streamingbench.tex
    sb_all = b["streamingbench"]["all"]
    sb_ep = b["streamingbench"]["episodic_memory"]
    g1_ep = base_lock["gate1"]["episodic memory"]
    g1_wk = base_lock["gate1"]["working memory"]
    supp_sb = SUPP_DIR / "supp_tab_s3_streamingbench.tex"
    supp_sb.write_text(
        "% Section S3 StreamingBench 4K replay + 784 focal diagnostic\n"
        "\\begin{table}[!htbp]\n\\centering\n"
        "\\caption{Matched-Budget StreamingBench 4K Accuracy (Upper) and 784-Slot Small-Cache Diagnostic (Lower).}\n"
        "\\label{tab:supp_sb}\n\\scriptsize\\setlength{\\tabcolsep}{1.1pt}\n"
        "\\begin{tabular}{@{}lrrrrrr@{}}\n\\toprule\n"
        "Subset (4K) & Qs & HERMES & FIFO & $\\Delta$ pp & 95\\% CI & $p$ \\\\\n\\midrule\n"
        f"All Real-Time (498) & {sb_all['questions']:,} & {sb_all['hermes_pct']:.2f}\\% & {sb_all['fifo_pct']:.2f}\\% & ${sb_all['delta_pp']:+.2f}$ & $[{sb_all['video_cluster_ci95_pp'][0]:+.2f}, {sb_all['video_cluster_ci95_pp'][1]:+.2f}]$ & {sb_all['mcnemar_p']:.3f} \\\\\n"
        f"Episodic Memory & {sb_ep['questions']:,} & {sb_ep['hermes_pct']:.2f}\\% & {sb_ep['fifo_pct']:.2f}\\% & ${sb_ep['delta_pp']:+.2f}$ & -- & {sb_ep['mcnemar_p']:.3f} \\\\\n"
        "\\midrule\nDiag. (784) & Qs & F-4K & F-784 & H-784 & Alloc $\\Delta$ & $p$ \\\\\n\\midrule\n"
        f"Episodic (correct) & 30 & {g1_ep['archived_fifo4k_correct']} & {g1_ep['correct']['fifo784']} & {g1_ep['correct']['hermes784']} & ${g1_ep['comparisons']['fifo784_minus_fifo4k']['median_paired_peak_allocated_mib']:.2f}$ & {g1_ep['comparisons']['fifo784_minus_fifo4k']['mcnemar_p']:.3f} \\\\\n"
        f"Working (correct) & 30 & {g1_wk['archived_fifo4k_correct']} & {g1_wk['correct']['fifo784']} & {g1_wk['correct']['hermes784']} & ${g1_wk['comparisons']['fifo784_minus_fifo4k']['median_paired_peak_allocated_mib']:.2f}$ & {g1_wk['comparisons']['fifo784_minus_fifo4k']['mcnemar_p']:.3f} \\\\\n"
        "\\midrule\n"
        "\\multicolumn{7}{@{}p{0.96\\columnwidth}@{}}{\\footnotesize 498 available videos (2,495 Qs: $493{\\times}5 + 5{\\times}6$; IDs 99--103 retain six source questions each. IDs 316 and 332 lack local annotation records, reason unknown). Token lengths are available for 175/2,495 questions. Post-hoc TOST margins $\\pm1.25/1.50$~pp clear, $\\pm1.00$ fails. FIFO-784 minus FIFO-4K median $-38.27$~MiB over 60 clips (4K median 2876.20). Lower panel $p{=}0.125/0.625$ compare FIFO-784 vs.\\ FIFO-4K; HERMES-784 vs.\\ FIFO-784 episodic $p{=}1.000$.} \\\\\n"
        "\\bottomrule\n\\end{tabular}\n\\end{table}\n",
        encoding="utf-8",
    )
    paths.append(supp_sb)

    # supp_tab_s3_clip245_16cells.tex
    st_abbr = {"chunk_prefill": "CP", "vision_tower": "VT", "qa_decode": "QD", "compression": "Comp", "projector_pool": "PP", "qa_prefill": "QP"}
    sweep_audit = {r["cell"]: r for r in ledgers["sweep_raw_and_offsets"]}
    sw_lines = []
    for r in b["merged"]["sweep"]:
        arm_s = "N" if r["arm"] == "native" else "S"
        star = "\\textsuperscript{*}" if not r.get("scored", True) else ""
        # runner-up in measured stages
        obs_s = sorted(r["observed_stages_mib"].items(), key=lambda x: -x[1])
        win_s, next_s = st_abbr[obs_s[0][0]], st_abbr[obs_s[1][0]]
        margin_s = obs_s[0][1] - obs_s[1][1]
        kv_lbl = f"{r['kv_budget']//1000}K" if r["kv_budget"] >= 1000 else str(r["kv_budget"])
        sw_lines.append(
            f"{r['model'].upper()} & {r['frames']} & {kv_lbl} & {arm_s}{star} & {sweep_audit[r['cell']]['raw_peak_mib']:,.2f} & {sweep_audit[r['cell']]['applied_offset_mib']:.2f} & {r['predicted_peak_MiB']:,.2f} & {r['allocated_mib']:,.2f} & {r['reserved_mib']:,.0f} & ${r['signed_error_mib']:+.2f}$ & {r['error_pct']:.2f} & {r['naive_error_mib']:,.2f} & {r['reserved_to_allocated']:.2f} & {win_s} & {next_s} & {margin_s:,.2f} \\\\"
        )
    supp_sw = SUPP_DIR / "supp_tab_s3_clip245_16cells.tex"
    supp_sw.write_text(
        "% Section S3 complete Clip-245 16-cell ledger\n"
        "\\begin{table*}[!t]\n\\centering\n"
        "\\caption{Complete 16-Cell Held-Out Sweep Ledger on Clip~245 (LLaVA-OneVision, \\capcode{4.45.0.dev0}; $\\Delta{=}\\text{Pred.}-\\text{Alloc.}$). All 16/scored 15 MedAE: raw 66.86/67.05~MiB; calibrated 26.56/23.98~MiB. \\textsuperscript{*}The 7B/F16/50K/native capacity-control cell is excluded only from the 15-cell scored subset.}\n"
        "\\label{tab:supp_clip245}\n\\scriptsize\\setlength{\\tabcolsep}{1.1pt}\n"
        "\\begin{tabular}{@{}lrrlrrrrrrrrrllr@{}}\n\\toprule\n"
        "Scale & $F$ & KV & Arm & Raw ($\\delta{=}0$) & $\\delta_s$ & Cal. Pred. & Alloc. & Res. & $\\Delta$ & $|\\Delta|\\,\\%$ & Naive & $r/a$ & Win & Next & Margin \\\\\n\\midrule\n"
        + "\n".join(sw_lines)
        + "\n\\bottomrule\n\\end{tabular}\n\\end{table*}\n",
        encoding="utf-8",
    )
    paths.append(supp_sw)

    # supp_tab_s3_pathb_14cells.tex
    pb_lines = []
    for r in b["session_a"]["rows"]:
        pb_lines.append(
            f"{r['sample']} & {r['model'].upper()} & {r['frames']} & {r['budget']:,} & {r['predicted']:,.2f} & {r['allocated']:,.2f} & {r['reserved']:,.0f} & ${r['signed_error_mib']:+.2f}$ & {r['pct']:.2f} & {r['pred_margin']:.2f} & {r['margin']:.2f} & {st_abbr[r['observed']]} \\\\"
        )
    supp_pb = SUPP_DIR / "supp_tab_s3_pathb_14cells.tex"
    supp_pb.write_text(
        "% Section S3 complete Path B 14-cell ledger\n"
        "\\begin{table*}[!t]\n\\centering\n"
        "\\caption{Complete 14-Cell Path~B Transition-Bracket (12 Rows) and Fixed-Configuration Clip 408 vs.\\ 227 (2 Rows) Ledger (Driver \\capcode{620.73.04}). Pred. Gap and Obs. Gap are unsigned winner-minus-runner-up margins (MiB), distinct from the signed decode-minus-prefill gap.}\n"
        "\\label{tab:supp_pathb}\n\\scriptsize\\setlength{\\tabcolsep}{2.6pt}\n"
        "\\begin{tabular}{@{}rlrrrrrrrrrl@{}}\n\\toprule\n"
        "Clip & Scale & $F$ & KV & Pred. & Alloc. & Res. & $\\Delta$ & $|\\Delta|\\,\\%$ & Pred. Gap & Obs. Gap & Stage \\\\\n\\midrule\n"
        + "\n".join(pb_lines)
        + "\n\\bottomrule\n\\end{tabular}\n\\end{table*}\n",
        encoding="utf-8",
    )
    paths.append(supp_pb)

    # supp_tab_s3_controls_parity_timing.tex (Tab 4 + Tab 5 + Tab 7 combined cleanly)
    cap_lines = []
    for cb in b["merged"]["capacity_boundaries"]:
        t16 = next(t for t in cb["thresholds"] if t["mib"] == 16384)
        t24 = next(t for t in cb["thresholds"] if t["mib"] == 24576)
        cap_lines.append(
            f"\\texttt{{{tex_escape(cb['cell'])}}} & {cb['allocated_mib']:,.2f} & {cb['reserved_mib']:,.0f} & {'Yes' if t16['allocated_below'] else 'No'} / {'Yes' if t16['reserved_below'] else 'No'} & {'Yes' if t24['allocated_below'] else 'No'} / {'Yes' if t24['reserved_below'] else 'No'} \\\\"
        )
    sa_ord = b["session_a"]["latency"]["orders"]
    t12_rows = []
    metric_specs = [
        ("stream_ttft_ms", "Streaming TTFT (ms)", ".2f"),
        ("qa_ttft_ms", "QA-only TTFT (ms)", ".3f"),
        ("answer_ms", "Answer latency (ms)", ".2f"),
        ("decode_tps", "Decode (tokens/s)", ".3f"),
        ("frames_s", "Frames/s", ".3f"),
        ("answers_s", "Answers/s", ".3f"),
    ]
    for sc in ("0.5b", "7b"):
        for mk, mlbl, fmt in metric_specs:
            cat = "replay" if mk in ("frames_s", "answers_s") else "visual"
            nfirst = sa_ord[f"{sc}/native-first/{cat}"][mk]
            sfirst = sa_ord[f"{sc}/all-first/{cat}"][mk]
            pool = sa_pool[sc][mk]
            d1, l1, h1 = nfirst["delta_ci"]
            d2, l2, h2 = sfirst["delta_ci"]
            t12_rows.append(
                f"{sc.upper()} & {mlbl} & {nfirst['native']:{fmt}} & {nfirst['all']:{fmt}} & ${d1:+{fmt}} [{l1:{fmt}}, {h1:{fmt}}]$ & {sfirst['native']:{fmt}} & {sfirst['all']:{fmt}} & ${d2:+{fmt}} [{l2:{fmt}}, {h2:{fmt}}]$ & {pool['wilcoxon_p']:.4f} \\\\"
            )
    import statistics as _st
    g0l_c = b["gate0_logits"]["comparisons"]
    s_b = g0l_c["split8_minus_baseline16"]["median_across_clips"]
    l_b = g0l_c["logits16_minus_baseline16"]["median_across_clips"]
    l_s = g0l_c["logits16_minus_split8"]["median_across_clips"]
    cap_alloc_med = _st.median(c["candidate_minus_baseline_mib"]["replay_peak_allocated_mib"] for c in b["gate0_capture"]["clips"])
    cap_res_med = _st.median(c["candidate_minus_baseline_mib"]["replay_peak_reserved_mib"] for c in b["gate0_capture"]["clips"])
    tw_hi = b["latency_tower"]["timing_candidate_minus_baseline_ms"]["vision_tower"]["high_ingestion_q1_q4"]
    lh_hi = b["latency_host"]["headline_lean_ttft"]
    tw_bf = sorted(tw_hi["baseline_first"]["pairs"])
    tw_cf = sorted(tw_hi["capture_first"]["pairs"])
    ctrl_lines = [
        f"\\texttt{{split8}} vs.\\ \\texttt{{base16}} & 5 & ${s_b['peak_allocated_change_mib']:+,.2f}$ & ${s_b['peak_reserved_change_mib']:+,.0f}$ & 5/5 \\\\",
        f"\\texttt{{logits16}} vs.\\ \\texttt{{base16}} & 5 & ${l_b['peak_allocated_change_mib']:+,.2f}$ & ${l_b['peak_reserved_change_mib']:+,.0f}$ & 5/5 \\\\",
        f"\\texttt{{logits16}} vs.\\ \\texttt{{split8}} & 5 & ${l_s['peak_allocated_change_mib']:+,.2f}$ & ${l_s['peak_reserved_change_mib']:+,.0f}$ & 5/5 \\\\",
        f"\\texttt{{capture}} vs.\\ \\texttt{{logits16}} & {len(b['gate0_capture']['clips'])} & ${cap_alloc_med:+,.2f}$ & ${cap_res_med:+,.0f}$ & {len(b['gate0_capture']['clips'])}/{len(b['gate0_capture']['clips'])} \\\\",
    ]
    captim_lines = [
        f"CUDA tower & Baseline first & 3 & ${tw_hi['baseline_first']['median']:+.2f}$ & Raw $[{tw_bf[0]:+.2f}, {tw_bf[1]:+.2f}, {tw_bf[2]:+.2f}]$ \\\\",
        f"Lean TTFT & Baseline first & 6 & ${lh_hi['baseline_first']['median_ms']:+.2f}$ & CI $[{lh_hi['baseline_first']['ci95_ms'][0]:+.2f}, {lh_hi['baseline_first']['ci95_ms'][1]:+.2f}]$ \\\\",
        f"CUDA tower & Capture first & 3 & ${tw_hi['capture_first']['median']:+.2f}$ & Raw $[{tw_cf[0]:+.2f}, {tw_cf[1]:+.2f}, {tw_cf[2]:+.2f}]$ \\\\",
        f"Lean TTFT & Capture first & 6 & ${lh_hi['capture_first']['median_ms']:+.2f}$ & CI $[{lh_hi['capture_first']['ci95_ms'][0]:+.2f}, {lh_hi['capture_first']['ci95_ms'][1]:+.2f}]$ \\\\",
    ]
    pair_rows = round2["timing"]["clip453"]["rows"]
    pair_by_scale = {(r["model"], r["pair_idx"]): r for r in pair_rows}
    assert len(pair_rows) == len(pair_by_scale) == 24
    pair_metric_keys = ("stream_ttft_ms", "qa_ttft_ms", "answer_ms", "decode_tps", "frames_s", "answers_s")
    from decimal import Decimal
    paired_lines = []
    for scale in ("0.5b", "7b"):
        rows = [pair_by_scale[scale, idx] for idx in range(1, 13)]
        original_ttft = [r["paired_question_deltas"]["stream_ttft_ms"] for r in rows]
        printed_ttft = [float(f"{v:.7g}") for v in original_ttft]
        # The printed numbers reproduce the exact signed-rank statistic.
        assert sorted(range(12), key=lambda i: abs(original_ttft[i])) == sorted(range(12), key=lambda i: abs(printed_ttft[i]))
        assert all((a > 0) == (b > 0) and (a == 0) == (b == 0) for a,b in zip(original_ttft,printed_ttft))
        for row in rows:
            assert row["parity"]
            order = "N" if row["order"] == "native_first" else "S"
            deltas = " & ".join(f"$ {Decimal(format(row['paired_question_deltas'][m], '+.7g')):+f} $" for m in pair_metric_keys)
            paired_lines.append(f"{scale.upper()} & {row['pair_idx']} & {order} & {deltas} " + r"\\")
        if scale == "0.5b":
            paired_lines.append(r"\midrule")
    paired_ledger = (
        r"\par\smallskip" + "\n"
        r"\setlength{\tabcolsep}{3pt}" + "\n"
        r"\begin{tabular}{@{}lrc*{6}{r}@{}}" + "\n"
        r"\toprule" + "\n"
        r"Scale & Pair & First & Str. & QA & Ans. & Tok/s & Frm/s & Ans/s \\" + "\n"
        r"\midrule" + "\n" + "\n".join(paired_lines) + "\n"
        r"\bottomrule" + "\n"
        r"\end{tabular}" + "\n"
        r"\par\smallskip\footnotesize Pair differences: all minus native, question-paired latency medians (Str., QA, Ans. in ms); other columns are throughput deltas. "
        r"N/S identify native/stack first. All 24 pairs have exact token parity; streaming TTFT Wilcoxon $p=0.00244/0.00098$ (0.5B/7B)." + "\n"
    )
    supp_cpt = SUPP_DIR / "supp_tab_s3_controls_parity_timing.tex"
    supp_cpt.write_text(
        "% Section S3 baseline controls, capacity boundaries, parity, and 12-row alternating timing ledger\n"
        "\\begin{table*}[!t]\n\\centering\n"
        "\\caption{Supporting 16~GiB Guarded Logits/Capture Controls (Upper) and Alternating-Order Capture Timing on Clip~453 (Lower).}\n"
        "\\label{tab:supp_controls_capture}\n\\scriptsize\\setlength{\\tabcolsep}{3pt}\n"
        "\\begin{tabular}{@{}lrrrr@{}}\n\\toprule\nComparison & Clips & $\\Delta$ Alloc.\\ (MiB) & $\\Delta$ Res.\\ (MiB) & Parity \\\\\n\\midrule\n"
        + "\n".join(ctrl_lines)
        + "\n\\midrule\nMetric & Run Order & Pairs & Median (ms) & 95\\% CI / Raw Pairs (ms) \\\\\n\\midrule\n"
        + "\n".join(captim_lines)
        + "\n\\bottomrule\n\\end{tabular}\n\\end{table*}\n\n"
        "\\begin{table*}[!t]\n\\centering\n"
        "\\caption{32~GiB Reference Boundary Crossings (4 Cells) and Exact 4K Greedy Parity (100/100 Across 10 Clips, 50 Questions per Backbone).}\n"
        "\\label{tab:supp_cap_parity}\n\\scriptsize\\setlength{\\tabcolsep}{3pt}\n"
        "\\begin{tabular}{@{}lrrcc@{}}\n\\toprule\nCell & Alloc. (MiB) & Res. (MiB) & Below 16~GiB (Alloc./Res.) & Below 24~GiB (Alloc./Res.) \\\\\n\\midrule\n"
        + "\n".join(cap_lines)
        + "\n\\midrule\n\\multicolumn{5}{@{}l@{}}{\\textbf{4K Greedy Parity:} 0.5B: 50/50 tokens \\& 50/50 choices; 7B: 50/50 \\& 50/50; Total: 100/100 (20/20 trace pairs).} \\\\\n"
        "\\bottomrule\n\\end{tabular}\n\\end{table*}\n\n"
        "\\begin{table*}[!t]\n\\centering\n"
        "\\caption{Alternating-Order Full-Stack Timing on Clip~453 (4K, $F{=}16$): 12 Summary Rows (Upper), All 24 Individual Paired Differences (Lower). Six Pairs per Order and Scale; Pooled Exact Wilcoxon $p$, Bonferroni $\\alpha/12=0.00417$.}\n"
        "\\label{tab:supp_t7_stack}\n\\scriptsize\\setlength{\\tabcolsep}{3.5pt}\n"
        "\\begin{tabular}{@{}llrrrrrrr@{}}\n\\toprule\n"
        "& & \\multicolumn{3}{c}{Native First ($n{=}6$)} & \\multicolumn{3}{c}{Stack First ($n{=}6$)} & \\\\\n"
        "\\cmidrule(lr){3-5}\\cmidrule(lr){6-8}\nScale & Metric & N & S & $\\Delta$ [95\\% CI] & N & S & $\\Delta$ [95\\% CI] & $p$ \\\\\n\\midrule\n"
        + "\n".join(t12_rows)
        + "\n\\bottomrule\n\\end{tabular}\n"
        + paired_ledger
        + "\\end{table*}\n",
        encoding="utf-8",
    )
    paths.append(supp_cpt)

    # supp_tab_s3_faketensor_30cells.tex (30 cells from results/faketensor_schedule_aware.json)
    ft_sa_json = json.loads((REPO_ROOT / "results/faketensor_schedule_aware.json").read_text(encoding="utf-8"))
    ft_lines = []
    for grp, cells in (("Clip~245", ft_sa_json["sweep"]["cells"]), ("Path~B", ft_sa_json["extra"]["cells"])):
        for r in cells:
            ft_lines.append(
                f"{grp} & \\texttt{{{tex_escape(r['cell'])}}} & {r['measured_allocated_mib']:,.2f} & {r['raw_peak_mib']:,.2f} & {r['raw_abs_err_mib']:.2f} & {r['cal_peak_mib']:,.2f} & {r['cal_abs_err_mib']:.2f} & \\texttt{{{tex_escape(r['cal_stage'])}}} & {r['standalone_memo_ms']/1000.0:.2f} \\\\"
            )
    supp_ft = SUPP_DIR / "supp_tab_s3_faketensor_30cells.tex"
    supp_ft.write_text(
        "% Section S3 complete 30-cell schedule-aware FakeTensor benchmark\n"
        "\\begin{table}[H]\n\\centering\n"
        "\\caption{Earlier Cross-Version Diagnostic: 30-Cell Schedule-Aware CPU \\capcode{FakeTensorMode} (\\capcode{Transformers 5.10.2}; 16 Clip~245 and 14 Path~B cells). Historical CPU model unverifiable; this runtime is not comparable with the pinned \\capcode{4.45.0.dev0} benchmark in Section~S5. Local analytical replay: 0.0084421~s median for the same 30 cells.}\n"
        "\\label{tab:supp_faketensor_30}\n\\scriptsize\\setlength{\\tabcolsep}{2.4pt}\n"
        "\\begin{tabular}{@{}llrrrrrrl@{}}\n\\toprule\n"
        "Suite & Cell & Meas. & Raw Pred. & $|\\text{Raw Err}|$ & Cal. Pred. & $|\\text{Cal Err}|$ & Cal. Stage & Cold (s) \\\\\n\\midrule\n"
        + "\n".join(ft_lines)
        + "\n\\bottomrule\n\\end{tabular}\n\\end{table}\n",
        encoding="utf-8",
    )
    paths.append(supp_ft)

    # supp_tab_c2_summary.tex (5 subarms, saturation split, cluster bootstrap, 4 flips, LOCO per cohort)
    subarm_lines = []
    for k_sub, v_sub in ft["subarms"].items():
        subarm_lines.append(
            f"Subarm: \\texttt{{{tex_escape(k_sub)}}} & {v_sub['n']} & {v_sub['raw_stage_acc']} & {v_sub['raw_median_abs_err_mib']:.2f} & {v_sub['cal_stage_acc']} ([{100*v_sub['cal_wilson95'][0]:.1f}, {100*v_sub['cal_wilson95'][1]:.1f}]\\%) & {v_sub['cal_median_abs_err_mib']:.2f}; distinct raw/cal {audit_c2['distinct_peaks_by_subarm'][k_sub]['distinct_raw_predicted_peaks']}/{audit_c2['distinct_peaks_by_subarm'][k_sub]['distinct_cal_predicted_peaks']} \\\\"
        )
    sat_split = ft["saturation_split"]
    for k_sat in ("saturated", "unsaturated"):
        v_sat = sat_split[k_sat]
        subarm_lines.append(
            f"Saturation: {k_sat} & {v_sat['n']} & {v_sat['raw_stage_acc']} & {v_sat['raw_median_abs_err_mib']:.2f} & {v_sat['cal_stage_acc']} ([{100*v_sat['cal_wilson95'][0]:.1f}, {100*v_sat['cal_wilson95'][1]:.1f}]\\%) & {v_sat['cal_median_abs_err_mib']:.2f} \\\\"
        )
    for k_loco, v_loco in loco["per_cohort"].items():
        subarm_lines.append(
            f"LOCO cohort: \\texttt{{{tex_escape(k_loco)}}} & {v_loco['cells']} ({v_loco['clips']} clips) & -- & -- & {v_loco['loco_stage_acc']} ([{100*v_loco['loco_stage_wilson95'][0]:.1f}, {100*v_loco['loco_stage_wilson95'][1]:.1f}]\\%) & {v_loco['loco_median_abs_err_mib']:.2f} (max {v_loco['loco_max_abs_err_mib']:.2f}) \\\\"
        )
    for scale, metrics in audit_c2["per_scale"].items():
        subarm_lines.append(f"Scale: {scale.upper()} & {metrics['n']} & -- & -- & {metrics['hits']}/{metrics['n']} & {metrics['medae_mib']:.2f} (max {metrics['maxae_mib']:.2f}) " + r"\\")
    cl_cal = ft["frozen_transfer_cluster_cal"]
    cl_raw = ft["frozen_transfer_cluster_raw"]
    raw_mb = ft.get("margin_bins_raw", {})
    raw_own_str = (
        f"Own $[0,10)$: {raw_mb['[0, 10)']['stage_acc']}, $[10,25)$: {raw_mb['[10, 25)']['stage_acc']}, $[25,50)$: {raw_mb['[25, 50)']['stage_acc']}, $\\ge 50$: {raw_mb['>= 50']['stage_acc']}"
        if raw_mb
        else "Own $[0,10)$: 11/21, $[10,25)$: 11/18, $[25,50)$: 9/9, $\\ge 50$: 22/24"
    )
    fd_map = {d["cell"]: d for d in c2["controlled_flip_details"]}
    flip_lines = []
    for f in flips:
        fd = fd_map[f["cell"]]
        cuts = ",".join(str(x) for x in fd["schedule_cutoffs_s"])
        flip_lines.append(
            f"\\texttt{{{tex_escape(f['cell'])}}} & {f['sample']} & \\texttt{{{cuts}}} & {fd['prompt_q']} & {fd['final_chunk_frames']} & {fd['peak_kv_slots']:,} & {f['measured_peak_mib']:,.2f} & \\texttt{{{tex_escape(f['measured_stage'])}}} & {f['raw_pred_mib']:,.2f} ({'OK' if f['raw_hit'] else 'X'}) & {f['cal_pred_mib']:,.2f} ({'OK' if f['cal_hit'] else 'X'}) \\\\"
        )
    primary_lines = []
    for scope, label in (("overall", "All 72 cells"), ("0.5b", "0.5B"), ("7b", "7B")):
        metrics = gamma_zero["metrics"]["c2"]["cal"][scope]
        qualified = gamma_zero["magnitude_qualified"]["cal"][scope]
        hit_list = " / ".join(str(qualified[k]) for k in ("10", "25", "50"))
        lo, hi = metrics["equal_clip_ci95"]
        primary_lines.append(
            f"{label} & {metrics['hits']}/{metrics['n']} & {100*metrics['equal_clip_accuracy']:.2f} "
            f"[{100*lo:.2f},{100*hi:.2f}] & {metrics['medae_mib']:.2f} & {metrics['maxae_mib']:.2f} & {hit_list} " + r"\\"
        )
    for scale in ("0.5b", "7b"):
        metrics = gamma_zero["matched_clip_scale"][scale]
        lo, hi = metrics["equal_clip_ci95"]
        primary_lines.append(
            f"Matched 8 clips, {scale.upper()} & {metrics['hits']}/{metrics['n']} & {100*metrics['equal_clip_accuracy']:.2f} "
            f"[{100*lo:.2f},{100*hi:.2f}] & {metrics['medae_mib']:.2f} & {metrics['maxae_mib']:.2f} & -- " + r"\\"
        )
    bias = gamma_zero["signed_errors"]["7b"]
    corr = round2["c2"]["diagnostics"]["winning_peak_correlations"]["7b"]["k"]
    primary_panel = (
        r"\par\smallskip\setlength{\tabcolsep}{4pt}" + "\n"
        r"\begin{tabular}{@{}lrrrrr@{}}" + "\n"
        r"\toprule" + "\n"
        r"\multicolumn{6}{@{}l}{Primary $\Gamma=0$ (frozen offsets), magnitude-qualified correct hits} \\" + "\n"
        r"Scope & Hits & Equal-clip \% [95\% CI] & MedAE & MaxAE & $\leq10/25/50$ MiB \\" + "\n"
        r"\midrule" + "\n" + "\n".join(primary_lines) + "\n"
        r"\bottomrule" + "\n"
        r"\end{tabular}" + "\n"
        r"\par\smallskip\footnotesize C2 subarm counts: 24, 24, 8, 8, 8. The unbalanced design has 16 clips $\times 2$ and 8 clips $\times 5$ cells; 7B has 8 clips $\times 2$ budgets. "
        rf"All 16 7B cells underpredict (signed peak-error range ${bias['min']:.2f}$ to ${bias['max']:.2f}$~MiB; within-7B correlation with peak context $r={corr:.3f}$). "
        r"Scale features $L,d,\kappa$ are perfectly confounded across the two scales in this design; the correlation does not isolate a unique missing physical term." + "\n"
    )
    supp_c2s = SUPP_DIR / "supp_tab_c2_summary.tex"
    supp_c2s.write_text(
        "% Section S4 Stage C2 Subarms, Saturation, Cluster Bootstrap, LOCO & 4 Causal Flips\n"
        "\\begin{table}[H]\n\\centering\n"
        "\\caption{Stage~C2 Subgroups, LOCO and Paired Schedule-Flip Summary (Historical $\\Gamma$; Upper), Primary $\\Gamma=0$ and Magnitude-Qualified Hits (Lower).}\n"
        "\\label{tab:supp_c2_summary}\n\\scriptsize\\setlength{\\tabcolsep}{2.0pt}\n"
        "\\begin{tabular}{@{}llrrL{1.70in}L{1.90in}@{}}\n\\toprule\n"
        "Breakdown Cohort & Scope ($n$) & Raw Acc. & Raw MedAE & Cal./LOCO Acc.\\ (95\\% CI) & MedAE (MiB) \\\\\n\\midrule\n"
        + "\n".join(subarm_lines)
        + f"\n\\midrule\nSchedule-blind ablation (cal.) & 72 cells & -- & -- & {c2_sb['cal_stage_acc']} ([{100*sb_ci[0]:.1f}, {100*sb_ci[1]:.1f}]\\%) & {audit_c2['gamma_ablation']['gamma_enabled']['blind_end']['medae_mib']:.2f} (equal-clip {c2_sb['equal_clip_stage_acc_pct']:.2f}\\%, secondary cell McNemar $p{{=}}{c2_sb['mcnemar_exact_p']:.5f}$) \\\\"
        + f"\n\\midrule\nMargin Bins: Raw (common vs.\\ own) & 72 cells & {c2['raw_stage_acc']} & {c2['raw_median_abs_err_mib']:.2f} & Common $[0,10)$: {mb_rc['[0, 10)']['raw_stage_acc']} ({mb_rc['[0, 10)']['raw_pct']:.1f}\\%), $\\ge 10$: 42/42 & {raw_own_str} \\\\"
        + f"\n\\midrule\nClip-Clustered (24 clips) & 72 cells & {100*cl_raw['mean_clip_stage_acc']:.2f}\\% & {cl_raw['median_clip_err_mib']:.2f} & {100*cl_cal['mean_clip_stage_acc']:.2f}\\% ([79.17, 93.75]\\%) & {cl_cal['median_clip_err_mib']:.2f} ([{cl_cal['clip_err_ci95'][0]:.2f}, {cl_cal['clip_err_ci95'][1]:.2f}]) \\\\\n"
        + "\n\\bottomrule\n\\end{tabular}\n\\par\\smallskip\n"
        "\\setlength{\\tabcolsep}{1.6pt}\n"
        "\\begin{tabular}{@{}lrlrrrlrrl@{}}\n\\toprule\nPaired Switch ($t,Q$; 0.5B/16K/all) & Clip & Cutoffs (s) & $Q$ & $f_{\\text{last}}$ & Peak KV & Meas. & Stage & Raw (Hit) & Cal. (Hit) \\\\\n\\midrule\n"
        + "\n".join(flip_lines)
        + "\n\\bottomrule\n\\end{tabular}\n"
        "\\par\\footnotesize Historical $\\Gamma$: duration-stratified 24-clip bootstrap 95\\% CI (unstratified 77.5--95.0\\%); clip sign/perm $p=0.0625$, secondary cell McNemar $p=0.03125$. Cell-level schedule contrast $+8.33$ pp (stratified clip-bootstrap 95\\% CI $[2.56,15.94]$ pp). LOCO MedAE overall 3.72~MiB, unsaturated (6 cells) 2.10~MiB. Primary statistics below use the complete Round-2 clip bootstrap.\n"
        + primary_panel
        + "\\end{table}\n",
        encoding="utf-8",
    )
    paths.append(supp_c2s)

    paths.append(write_s4_closure(audit, round2))
    paths.extend(write_part3_tables(part3, TAB_DIR, SUPP_DIR, audit, gpu, round2))
    paths.append(write_gpu_closure_tables(gpu, round2))
    return paths



def write_gpu_closure_tables(gpu: dict, round2: dict) -> pathlib.Path:
    """Generate the final GPU follow-up tables from the independent lock."""
    p1, p2, p3, p4 = (gpu[k] for k in ("p1", "p2", "p3", "p4"))
    parts = []
    sensitivity = round2["g4"]["p1_sensitivity"]
    p4_round2 = round2["timing"]["p4"]
    rows = []
    for r in p1["snapshots"]:
        clip = r["cell"].split("-")[0]
        label = f"{clip}/{r['model']}/{int(r['k']-r['q']-(14 if r['model'] in ('1b','8b') else 13))//1000}K"
        rows.append([label, r["q"], r["k"], f"{r['lean_mib']:.2f}", f"{r['traced_mib']:.2f}",
                     f"{r['mask0_bytes']:,}", f"{r['mask1_bytes']:,}", f"{r['bool_aligned_bytes']:,}",
                     f"{r['kv_repeat_bytes']:,}", str(r["hidden_block_count"])])
    parts.append(table("tab:supp-gpu-p1", "P1 allocator peak size signatures, five all-arm cells.", "lrrrrrrrrr",
        ["Clip/model/$B$", "$q$", "$k$", "Lean", "Trace", r"$\mu_0$ (B)", r"$\mu_1$ (B)", "Bool (B)", "$4kd$ (B)", "$2qd$ blocks"], rows,
        r"Lean/trace in MiB. Two approximately $2qk$ mask blocks and one half-size approximately $qk$ Boolean block are consistent with $2qk$, $16q\lceil k/8\rceil$, and $8q\lceil k/8\rceil$ bytes. Two $2kd$ allocations and four or five $2qd$ blocks coexist in the reconstructed peak. The table uses $k$ while Eq.~(S10) uses $k+1$: $\mu_0$ increases by 6,272--8,192 B. The fifth $2qd$ block adds 7.0 MiB (InternVL3-1B) or 28.0 MiB (8B). The 349/1B/16K G4 target is traced "
        + f"{sensitivity['reference_349_1b_16k']['g4_measured_mib']:.2f} MiB; P1 lean peak is {sensitivity['reference_349_1b_16k']['g5_lean_mib']:.2f} MiB. "
        + "Sizes imply the candidate shapes; stacks are truncated and reconstruction is 14.16--53.58 MiB below measured peak.",spacing=3,anchored=True))
    rows=[]
    for group, metrics in [("G4",p1["rescore"]["g4"]["metrics"]),
                           *(("C1+C4" if group == "all" else group.upper(),data) for group,data in p1["rescore"]["retrospective"]["metrics"].items())]:
        for key,label in (("full","Full"),("p1","+ P1 (post-hoc)")):
            r,c=metrics[key]["raw"],metrics[key]["cal"]
            rows.append([group,label,f'{r["hits"]}/{r["n"]}',f'{r["medae_mib"]:.2f}',f'{r["maxae_mib"]:.2f}',
                         f'{c["hits"]}/{c["n"]}',f'{c["medae_mib"]:.2f}',f'{c["maxae_mib"]:.2f}'])
    medians = sensitivity["16k_median_configurations"]
    residuals = "; ".join(
        f"{model}: {num(data['medians']['p1_cp_residual_mib'], 5, True)} / {num(data['medians']['single_mask_residual_mib'], 5, True)}"
        for model, data in medians.items()
    )
    def medae_for(group, key):
        return sensitivity[group]["metrics"][key]["cal"]["medae_mib"]
    sensitivity_note = (
        " Calibrated sensitivity MedAE (G4 / C1+C4, MiB): "
        + "; ".join(f"{label} {medae_for('g4', key):.5f} / {medae_for('c1_c4', key):.5f}"
                    for key, label in (("p1_mask_k", r"$2qk$"), ("p1_iv3_10qd", r"InternVL3 $10qd$"), ("p1_mask_k_iv3_10qd", "both")))
        + ". Stage hits stay at 128/128 and 26/26, respectively. The 16K-all median CP residuals from Eq.~(S10) / single-mask diagnostic (MiB, prediction minus measurement) are " + residuals + "."
    )
    parts.append(table("tab:supp-gpu-rescore","Post-hoc three-mask attention rescore, all 128 G4 and 26 retrospective cells.","llrrrrrr",
        ["Cohort","Equation","Raw hits","Raw MedAE","Raw MaxAE","Cal. hits","Cal. MedAE","Cal. MaxAE"],rows,
        r"Errors in MiB. Full is the unchanged 4.57.1 prospective equation applied to each cohort; it differs from the earlier C1/C4 retrospective correction. P1 uses no fitted parameters; G4 calibrated distinct configurations 16/16. This is retrospective evaluation on existing cells, including one snapshot cell." + sensitivity_note,spacing=4,anchored=True))
    rows=[]
    by_id={r["id"]:r for r in p2["rows"]}
    for r in p2["pairs"]:
        a,b=by_id[r["first"]],by_id[r["second"]]
        rows.append([r["sample"],r["copies"],f'{a["vt_mib"]:.5f}',f'{a["cp_mib"]:.5f}',f'{b["cp_mib"]:.5f}',
                     f'{r["delta_mib"]:+.5f}',len(a["growth_events"]),f'{a["growth_delta_bytes"]:,}',f'{a["growth_new_peak_bytes"]/2**20:.2f}'])
    parts.append(table("tab:supp-gpu-p2","P2 rotary growth: fixed-length timing contrast, 322 versus 326 s.","rrrrrrrrr",
        ["Clip","$J$","VT (MiB)","CP 322","CP 326","Gap delta","Events","Growth delta (B)","New peak (MiB)"],rows,
        r"All winners VT; CP columns and gap delta in MiB. Growth capacity 32768 to 33137. For $J=24$, 24 events each add $2\lceil369\cdot64\cdot2/512\rceil\cdot512=95{,}232$ B (512-B CUDA allocator blocks); for $J=1$, the one measured growth event adds 671,744 B including other live allocations. The latter differs from the overall CP--VT delta (44,544 B). Traced/untraced $J=24$ on clip 84 agree.",spacing=4,anchored=True))
    r=p3["g1_retry"]; g=p3["g3_retry"]
    rows=[
        ["Cold loads (113)","10/10","1 / 1 / 1","1 / 1","0 guards"],
        ["Cold loads (132)","10/10","1 / 1 / 1","1 / 1","0 guards"],
        ["492-saturated20/140","2/2","--","--",f'{r["saturated20_mib"]:.4f} / {r["saturated140_mib"]:.4f} MiB'],
        ["158 max-shape","1/1","--","--",f'{g["peak_mib"]:.2f} / {g["measured_mib"]:.2f} MiB'],
    ]
    parts.append(table("tab:supp-gpu-p3","P3 cold-load rotary audit and clean retry ledger.","llrrl",
        ["Probe","OK","Unique inv/cos/sin hashes","Recompute ULP cos/sin","Outcome"],rows,
        rf"20/20 cold loads: FP32 inverse frequencies and FP16 tables identical across layers. GPU recomputation differs by one ULP; historical offending-layer mismatch did not recur. G1 saturated null gap {r['delta_mib']:+.6f} MiB, both QD, 8/8 nulls pass after retry. G3 error {g['abs_error_mib']:.2f} MiB, {g['gpu_wall_s']:.3f} s, 16/16 complete, combined MedAE {p3['g3_updated_medae_mib']:.2f} MiB (historical reference precision); stage N/A.",spacing=4,anchored=True))
    rows=[]
    for r in p4["by_clip_order"]:
        m=r["medians"]
        rows.append([r["clip"],r["order"].replace("_"," "),r["pairs"],num(m["stream_ttft_ms"], 2, signed=True),
                     num(m["qa_ttft_ms"], 3, signed=True),num(m["answer_ms"], 2, signed=True),num(m["frames_s"], 3, signed=True)])
    m=p4["pooled"]
    rows.append(["All","both",18,num(m["stream_ttft_ms"]["median"], 2, signed=True),num(m["qa_ttft_ms"]["median"], 3, signed=True),
                 num(m["answer_ms"]["median"], 2, signed=True),num(m["frames_s"]["median"], 3, signed=True)])
    arm_med = p4_round2["metrics"]["stream_ttft_arm_med_delta"]
    q_paired = p4_round2["metrics"]["stream_ttft_qpaired_delta"]
    note = (
        "All 36 workers OK; 18/18 exact greedy parity. The All row is the median across all 18 individual pairs (not the median of stratum medians). "
        f"Stream TTFT arm-median {num(arm_med['pair_median'], 2, True)} ms ($p={arm_med['pair_wilcoxon_p']:.4f}$); "
        f"question-paired {num(q_paired['pair_median'], 2, True)} ms ($p={q_paired['pair_wilcoxon_p']:.5f}$). "
        f"{arm_med['negative_clip_medians']}/{arm_med['n_clips']} negative clip medians ($p={arm_med['clip_sign_p']:.2f}$). "
        r"Two-sided exact signed rank across pairs; exact sign test across three clips. Bonferroni $\alpha/12=0.00417$ and $\alpha/3=0.0167$. "
        + f"Clip-clustered 95\\% stream median CI (arm-median): [{arm_med['clip_clustered_ci95'][0]:.2f}, {arm_med['clip_clustered_ci95'][1]:.2f}] ms; "
        + f"question-paired: [{q_paired['clip_clustered_ci95'][0]:.2f}, {q_paired['clip_clustered_ci95'][1]:.2f}] ms (10,000 clip-resampling draws, seed 20261223)."
    )
    parts.append(table("tab:supp-gpu-p4",r"P4 multi-clip \capcode{7B/4K} alternating-order timing.","llrrrrr",
        ["Clip","Order","Pairs","Stream TTFT (ms)","QA TTFT (ms)","Answer (ms)","Frames/s"],rows,
        note,spacing=4,anchored=True))
    pair_rows = []
    assert len(p4_round2["rows"]) == 18
    for r in p4_round2["rows"]:
        pair_rows.append([
            r["clip"],r["order"].replace("_"," "),r["pair_idx"],
            num(r["stream_ttft_arm_med_delta"],6,True),num(r["stream_ttft_qpaired_delta"],6,True),
            num(r["qa_ttft_delta"],6,True),num(r["answer_ms_delta"],6,True),
            num(r["fps_delta"],6,True),"yes" if r["parity"] else "no",
        ])
    parts.append(table("tab:supp-gpu-p4-pairs","P4 complete individual timing-pair deltas.","llrrrrrrc",
        ["Clip","Order","Pair",r"Stream $\Delta_a$",r"Stream $\Delta_q$","QA TTFT","Answer","Frames/s","Parity"],
        pair_rows,
        r"All values are all minus native; times in ms. $\Delta_a$ is the difference of within-arm medians; $\Delta_q$ is the median of within-question differences. Pair indices are zero-based within clip/order. Exact signed-rank probabilities use the individual differences; the six-decimal display preserves the signed ranks.",spacing=3,anchored=True))
    path=SUPP_DIR/"supp_tab_gpu_closure.tex"
    path.write_text("% Generated from GPU closure and Round-2 audit locks.\n"+"\n".join(parts),encoding="utf-8")
    return path


def write_s4_closure(audit: dict, round2: dict) -> pathlib.Path:
    """Write post-audit supplemental tables from the exact evidence ledger."""
    c2, c3 = audit["c2"], audit["c3"]
    path = SUPP_DIR / "supp_tab_s4_closure.tex"
    rows = []

    def table(caption, label, alignment, header, data, note="", panel=""):
        rows.extend([
            r"\begin{table}[H]", r"\centering",
            rf"\caption{{{caption}}}", rf"\label{{{label}}}",
            r"\scriptsize\setlength{\tabcolsep}{3pt}",
            rf"\begin{{tabular}}{{@{{}}{alignment}@{{}}}}",
            r"\toprule", header + r" \\", r"\midrule",
            *[row + r" \\" for row in data],
            r"\bottomrule", r"\end{tabular}",
            *([panel] if panel else []),
            *([r"\par\smallskip\footnotesize " + note] if note else []),
            r"\end{table}", "",
        ])

    bins = c2["baseline_margin_bins"]
    methods = ("Heuristic", "Clip-245 lookup", "Schedule-blind", "Ours Raw", "Ours Cal")
    data = [
        f"${label}$ & " + " & ".join(f"{bins[key]['hits'][method]}/{bins[key]['n']}" for method in methods)
        for key, label in (("[0,10)", "[0,10)"), ("[10,25)", "[10,25)"), ("[25,50)", "[25,50)"), (">=50", r"\ge50"))
    ]
    table(
        "Stage hits by original calibrated two-stage margin (MiB), common membership across baselines.",
        "tab:supp_c2_margin_bins", "lrrrrr",
        "Margin & Heuristic & Clip-245 lookup & Schedule-blind & Ours Raw & Ours Cal", data,
        r"Of 72 cells, all 42 with $\Delta_{1,2}\ge10$~MiB are correct after calibration (MedAE 19.23~MiB). The low-margin bin contains all seven misses.",
    )

    stages = {"chunk_prefill": "CP", "vision_tower": "VT", "qa_decode": "QD",
              "compression": "Comp", "projector_pool": "PP", "qa_prefill": "QP"}
    misses = c2["misses"]
    data = [
        rf"\texttt{{{tex_escape(r['cell'])}}} & {stages[r['predicted_stage']]} & {stages[r['measured_stage']]} & "
        rf"{stages[r['measured_runner_up']]} & {r['predicted_margin_mib']:.2f} & {r['measured_stage_gap_mib']:.2f}"
        for r in misses
    ]
    table(
        "All seven calibrated Stage~C2 misses, predicted margins and measured top-two stage gaps (MiB).",
        "tab:supp_c2_margin_misses", "llllrr",
        r"Cell & Pred. stage & Meas. winner & Meas. next & Pred. $\Delta_{1,2}$ & Meas. gap",
        data,
    )

    modes = round2["c2"]["gamma_modes"]
    variants = (
        ("cal", "Schedule-aware"), ("end_collapse", "End collapse"),
        ("uniform_cutoff", "Uniform cutoff"), ("factual_relocation", "Factual relocation"),
        ("saturated_proxy", "Saturated proxy"),
    )
    def metric_cols(record):
        return f"{record['hits']}/{record['n']} & {record['medae_mib']:.2f} & {record['maxae_mib']:.2f}"
    def gamma_metric(mode, variant):
        return mode["metrics"]["c2"]["cal"]["overall"] if variant=="cal" else mode["schedule_comparisons"][variant]["ablation"]
    data = [
        f"{label} & {metric_cols(gamma_metric(modes['gamma_zero'], key))} & {metric_cols(gamma_metric(modes['gamma_enabled'], key))}"
        for key, label in variants
    ]
    paired_test_rows = []
    for modekey, name in (("gamma_zero", "0"), ("gamma_enabled", "Legacy")):
        for key, label in variants[1:]:
            v = modes[modekey]["schedule_comparisons"][key]
            clip, cell = v["clip"], v["cell"]
            def pp(a, b): return f"{100*a:+.2f}, {100*b:+.2f}"
            paired_test_rows.append(
                f"{name} & {label} & {clip['b']},{clip['c']} & {clip['p_raw']:.6g}/{clip['p_holm']:.6g} & "
                f"{clip['permutation_p_raw']:.6g}/{clip['permutation_p_holm']:.6g} & {cell['b']},{cell['c']} & "
                f"{cell['p_raw']:.6g}/{cell['p_holm']:.6g} & [{pp(*v['equal_clip_ci95'])}] & [{pp(*v['cell_weighted_ci95'])}] "
                + r"\\"
            )
    paired_panel = (
        r"\par\smallskip\setlength{\tabcolsep}{1.7pt}"+"\n"
        r"\begin{tabular}{@{}ll*{7}{r}@{}}"+"\n"
        r"\toprule"+"\n"
        r"$\Gamma$ & Ablation & Clip $(b,c)$ & Sign $p/p_H$ & Perm. $p/p_H$ & Cell $(b,c)$ & McN. $p/p_H$ & Clip CI (pp) & Cell CI (pp) \\"+"\n"
        r"\midrule"+"\n"+"\n".join(paired_test_rows)+"\n"
        r"\bottomrule"+"\n"+r"\end{tabular}"
    )
    table(
        r"Schedule ablation with Primary $\Gamma=0$ and Historical $\Gamma$ (MiB); Exact Paired Aware-minus-Ablation Inference (Lower).",
        "tab:supp_c2_gamma", "lrrrrrr",
        r"Variant & $\Gamma=0$ hits & MedAE & MaxAE & Legacy hits & MedAE & MaxAE", data,
        r"$b,c$ count positive/negative paired accuracy effects at clip level and discordant stage hits at cell level. $p_H$ uses Holm across four ablations within each mode and test; two-sided exact sign, clip sign-flip permutation, and cell McNemar. "
        r"Clip-clustered (10,000 draws) intervals use equal-clip and pooled-cell weighting. The primary Gamma-zero End-collapse clip sign/permutation $p=0.25$, Holm $p=0.75$; historical $p=0.0625$, Holm $p=0.25$. "
        r"Uniform cutoff outlier: exact MaxAE 982.23~MiB (982.24 against the rounded reference) at \texttt{158-0.5b-f16-kv16000-native}; earlier chunk length reduces the $6Vq$ projection by 1,072,512,000~B and increases other terms by 55,805,952~B (net 969.61~MiB peak decrease).", panel=paired_panel,
    )

    data = []
    def screen_row(record, label, cap_label, alloc_label, scope_label):
        t = record["table"]
        tp, fp = (t["EXCEEDS"][key] for key in ("OOM", "OK"))
        fn, tn = (t["BOUNDARY_ABSTAIN"][key] for key in ("OOM", "OK"))
        assert tp + fp + fn + tn == record["n"]
        assert record["precision"] == tp/(tp+fp)
        assert record["recall"] == tp/(tp+fn)
        assert record["abstain_rate"] == (fn+tn)/record["n"]
        return (f"{label} & {cap_label} & {alloc_label} & {scope_label} & {record['n']} & {tp} & {fp} & "
                f"{fn} & {tn} & {record['precision']:.3f} & {record['recall']:.3f} & {record['abstain_rate']:.3f}")
    for method, label in (("full_analytical_cal_mib", "Analytical cal."),
                          ("scalar_cal_mib", r"$W+\kappa B+\delta_{\mathrm{base}}$"),
                          ("g3_probe_mib", "G3 probe"), ("upper_cal_mib", "Schedule-free upper cal."),
                          ("always_flag", "Always-Flag")):
        for cap, cap_label in (("target_pool_cap_mib", r"$C_{\mathrm{pool}}$"),
                               ("effective_usable_cap_mib", r"$C_{\mathrm{usable}}$")):
            for allocator, alloc_label in (("default", "Default"), ("expandable_segments:True", "Expand.")):
                for scope, scope_label in (("pairs", "Pairs"), ("distinct_configs", "Distinct")):
                    if method == "always_flag":
                        record = round2["c3"]["always_flag"][cap][allocator][scope]
                    else:
                        record = c3["c3_confusion"]["cohorts"][method][cap][allocator][scope]
                    data.append(screen_row(record, label, cap_label, alloc_label, scope_label))
    assert len(data) == 40
    envelope = c3["schedule_free_envelope"]["C2_calibrated"]
    table(
        "Algorithm~1 C3 Screening Contingencies and Always-Flag and Scalar Baselines.",
        "tab:supp_c3_screening", "llllrrrrrrrr",
        "Predictor & Threshold & Allocator & Unit & $n$ & E/OOM & E/OK & A/OOM & A/OK & Precision & Recall & Abstain", data,
        r"E (EXCEEDS) when predicted peak strictly exceeds cap, otherwise A (BOUNDARY ABSTAIN). Always-Flag selects E for every row. Precision = flagged OOM / flags; recall = flagged OOM / all OOM; abstain = abstentions / $n$. "
        r"Always-Flag default precision 94.1\% (16/17) or 90.9\% (10/11 distinct); recall 100\%. G3 covers four overlapping successful-probe runs per allocator (three distinct configurations). "
        rf"Scalar offset {c3['c3_confusion']['scalar_offset_mib']:.2f}~MiB; schedule-free envelope covers {envelope['overestimates_or_equal']}/{envelope['n']} C2 measured peaks (factual maximum prompt length is an oracle bound).",
    )

    data = []
    for method, metrics in c3["anchor_regression"]["models"].items():
        for cohort, label in (("C2", "C2"), ("benchmark_102", "All 102")):
            reg = metrics[cohort]["stagewise_peak"]
            direct = metrics[cohort]["direct_peak"]
            data.append(f"5-anchor & {label} & {method.capitalize()} & {metrics['alpha']} & {reg['stage_hits']}/{reg['n']} & "
                        f"{reg['median_abs_error_mib']:.2f} & {reg['max_abs_error_mib']:.2f} & {direct['median_abs_error_mib']:.2f} & {direct['max_abs_error_mib']:.2f}")
    regression = round2["regression"]["results"]
    for feature, feature_label in (("pooled", "Pooled"), ("per_scale_compact", "Per-scale")):
        for split, split_label in (("A_clip245", "A"), ("B_clip245_plus_pathB", "B"), ("C_c2_loco", "C")):
            for method, method_label in (("linear", "OLS"), ("ridge_alpha_1", "Ridge"), ("ridge_cv", "CV-Ridge")):
                record = regression[feature][split][method]
                alpha = sorted({f["alpha"] for f in record["fits"]})
                alpha_text = "/".join(f"{value:g}" for value in alpha)
                direct = record["direct_peak"]
                data.append(
                    f"{feature_label} & {split_label} & {method_label} & {alpha_text} & {record['hits']}/{record['n']} & "
                    f"{record['medae_mib']:.2f} & {record['maxae_mib']:.2f} & {direct['medae_mib']:.2f} & {direct['maxae_mib']:.2f}"
                )
    assert len(data) == 22
    table(
        "Training-Only Per-Stage Empirical Estimators: Anchor Negative Control, Multi-Budget, Multi-Scale, and Leave-One-Clip-Out Regression.",
        "tab:supp_anchor_regression", "llllrrrrr",
        r"Features & Set & Estimator & $\alpha$ & Stage hits & Peak MedAE & Peak MaxAE & Direct MedAE & Direct MaxAE", data,
        r"All errors (MiB). Anchor five Clip-453 arms use eight features, five constant, hence no identifiable scale/budget extrapolation. Pooled seven features include $W,c_{\max},q_{\max},Q_{\max},\sigma_{\log},\sigma_{\rm cap},J$; compact fits use three variable features per scale. "
        r"A: 16 Clip-245 cells; B: 30 Clip-245 + Path B cells; C: nested C2 LOCO, 24 clip holdouts. All 18 empirical fits predict every C2 cell; six stage models yield stage and max peak, independent direct model predicts peak only. OLS minimum norm on deficient rank; ridge with training-only standardized features/intercepts. "
        r"CV uses cell holdout for A (one clip), clip holdout for B/C, selecting from $[10^{-4},10^{-3},10^{-2},0.1,1,10,100]$; multiple printed $\alpha$ are distinct choices over scales/folds.",
    )
    path.write_text("\n".join(rows), encoding="utf-8")
    return path


# Commit 31 main figures. This renderer reads frozen study records and writes only
# the five main figure PDFs. Older figure entry points reproduce earlier layouts.
def build_round_two_main_figures(lock: dict, *, preserve_fig1: bool = False) -> list[pathlib.Path]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import FancyBboxPatch, Patch
    from tcsvt_plot_style import (
        CHARCOAL, GRID_GRAY, PLUM, SAGE_TEAL, SLATE_BLUE, SLATE_GRAY,
        SOFT_AMBER, SOFT_BLUE, SOFT_PLUM, SOFT_TEAL, SOFT_TERRACOTTA,
        TERRACOTTA, MUTED_GRAY, hatch_bar, setup_tcsvt_mpl, style_axes,
    )

    setup_tcsvt_mpl()
    plt.rcParams["mathtext.fontset"] = "dejavusans"
    round2 = json.loads((TCSVT_DIR / "audit_round2_lock.json").read_text(encoding="utf-8"))
    audit = json.loads((TCSVT_DIR / "audit_closure_lock.json").read_text(encoding="utf-8"))
    part3 = json.loads((TCSVT_DIR / "part3_numbers_lock.json").read_text(encoding="utf-8"))
    FIG_DIR.mkdir(exist_ok=True)
    paths = []

    def save(figure, name):
        path = FIG_DIR / name
        figure.savefig(path, bbox_inches=None,
                       metadata={"CreationDate": None, "ModDate": None})
        plt.close(figure)
        paths.append(path)

    # Figure 1. The boxes share a single persistent-state strip.
    fig = plt.figure(figsize=(7.16, 2.70))
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set(xlim=(0, 516), ylim=(0, 194))
    ax.axis("off")

    def box(x, y, width, height, title, detail, fill, edge=SLATE_GRAY, dash="-"):
        ax.add_patch(FancyBboxPatch((x, y), width, height, boxstyle="round,pad=0.25,rounding_size=3",
                                    ec=edge, fc=fill, lw=1.0, ls=dash))
        ax.text(x + width / 2, y + height / 2 + 7, title, ha="center", va="center",
                fontsize=9.2, weight="bold", color=CHARCOAL)
        ax.text(x + width / 2, y + height / 2 - 7, detail, ha="center", va="center",
                fontsize=9.0, color=CHARCOAL, linespacing=0.97)

    def arrow(x0, y0, x1, y1, style="-|>"):
        ax.annotate("", xy=(x1, y1), xytext=(x0, y0), annotation_clip=False,
                    arrowprops={"arrowstyle": style, "color": SLATE_GRAY,
                                "linewidth": 0.9, "mutation_scale": 8,
                                "shrinkA": 0, "shrinkB": 0})

    ax.text(8, 184, "(a) Streaming execution and persistent state", weight="bold", fontsize=10)
    stages = [
        ("Vision", "frame\ntokens", SOFT_BLUE), ("Projector", "pool\nembeds", SOFT_BLUE),
        ("Chunk\nprefill", "append KV", SOFT_TERRACOTTA),
        ("FIFO", "evict /\ncompact", SOFT_AMBER),
        ("QA prefill", "query KV", SOFT_TEAL), ("QA decode", "16-step\ncap", SOFT_TEAL),
    ]
    box(8, 123, 62, 48, "Video", "0.5 frames/s", "white", dash=":")
    for i, (title, detail, fill) in enumerate(stages):
        x = 79 + 72 * i
        box(x, 123, 63, 48, title, detail if "\n" not in title else "\n" + detail, fill)
        arrow(x - 9, 147, x - 0.8, 147)
        arrow(x + 31.5, 121.5, x + 31.5, 109.5, "<|-|>")
    ax.add_patch(FancyBboxPatch((79, 87), 423, 19, boxstyle="round,pad=0.2,rounding_size=3",
                                ec=SLATE_GRAY, fc="white", lw=1, ls="--"))
    ax.text(290.5, 96.5, "Persistent state: weights  |  stream KV  |  positions  |  rotary tables",
            ha="center", va="center", weight="bold", fontsize=9)
    ax.text(8, 72, "(b) Known-schedule replay and exceedance screen", weight="bold", fontsize=10)
    box(8, 19, 105, 41, "Validate inputs", "schedule, model, cap", "white", dash=":")
    box(128, 19, 111, 41, "Replay lifetimes", "Eqs. (1)–(8)", SOFT_BLUE)
    box(254, 19, 111, 41, "Stage maxima", "peak, stage, margin", SOFT_PLUM)
    box(380, 19, 122, 41, "Compare to cap", "flag exceedance", SOFT_TERRACOTTA)
    for start in (113, 239, 365):
        arrow(start + 1, 39.5, start + 13.5, 39.5)
    ax.text(8, 6, "Invalid inputs stop replay. A non-flagged prediction remains unverified.",
            fontsize=9, color=CHARCOAL)
    if preserve_fig1:
        plt.close(fig)
    else:
        save(fig, "fig1_lifecycle_overview.pdf")

    # Figure 2. The reference curves use the archived legacy envelope and offsets.
    import zipfile
    from types import SimpleNamespace
    # The archived prediction equations live in the repository's top-level scripts.
    equation_dir = str(REPO_ROOT / "scripts")
    if equation_dir not in sys.path:
        sys.path.insert(0, equation_dir)
    import streaming_memory_model as smm

    base = lock["baseline_32g"]["merged"]
    offsets = base["calibration_offsets_mib"]
    with zipfile.ZipFile(REPO_ROOT / "evidence/archives/streaming-memory-32g-2026-12-11/run.zip") as archive:
        job245 = json.loads(archive.read("run/cells/245-7b-f16-kv16000-all/attribution/job.json"))
    with zipfile.ZipFile(REPO_ROOT / "evidence/archives/path-b-32g-2026-12-13/path_b_32g_run.zip") as archive:
        clips = {}
        for clip in (408, 227):
            prefix = f"{clip}-0.5b-f16-kv16000-all-attribution/"
            clips[clip] = (json.loads(archive.read(prefix + "job.json")),
                           json.loads(archive.read(prefix + "attempt1.json"))["stages"])

    def stage_mib(job, budget):
        shape = SimpleNamespace(model="7b" if job is job245 else "0.5b", frames=16, budget=int(budget), arm="all")
        stages = smm.stage_bytes(shape, [tuple(x) for x in job["schedule"]], int(job["prefix"]))
        return {stage: size / 2**20 + offsets[stage] for stage, size in stages.items()}

    fig, (left, right) = plt.subplots(1, 2, figsize=(7.16, 2.76))
    fig.subplots_adjust(left=.087, right=.985, top=.705, bottom=.225, wspace=.32)
    grid = np.unique(np.r_[np.geomspace(784, 50000, 66).astype(int), 8904, 16000])
    curves = [stage_mib(job245, b) for b in grid]
    for key, name, color, linestyle in (
        ("qa_decode", "QD pred.", SAGE_TEAL, "-"),
        ("chunk_prefill", "CP pred.", TERRACOTTA, "-."),
        ("vision_tower", "VT pred.", SLATE_BLUE, "--"),
    ):
        left.plot(grid, [r[key] / 1024 for r in curves], label=name, color=color, ls=linestyle)
    for arm, name, color, marker in [
        ("native", "Native meas.", SLATE_GRAY, "X"), ("all", "All meas.", CHARCOAL, "*"),
    ]:
        measured = sorted((r for r in base["sweep"] if r["model"] == "7b" and r["arm"] == arm),
                          key=lambda r: r["kv_budget"])
        left.plot([r["kv_budget"] for r in measured], [r["allocated_mib"] / 1024 for r in measured],
                  ls=":" if arm == "native" else "None", color=color, marker=marker, ms=6, label=name)
    left.axvline(8904, color=SLATE_GRAY, ls=":", lw=1)
    left.text(9250, 24.1, "B* = 8.90K", fontsize=9)
    left.set(xscale="log", xlim=(650, 62000), ylim=(14, 26.5),
             xticks=[784, 4000, 16000, 50000], xticklabels=["784", "4K", "16K", "50K"],
             xlabel="FIFO KV budget (log slots)", ylabel="Peak allocated (GiB)")
    left.legend(loc="lower left", bbox_to_anchor=(-.035, 1.02), ncol=3, frameon=False,
                columnspacing=.63, handletextpad=.36, handlelength=1.22)
    fig.text(.08, .972, "(a) 7B, F=16, Clip 245: crossover", weight="bold", fontsize=10, va="top")

    transition = round2["c2"]["gamma_modes"]["gamma_zero"]["metrics"]["path_b"]["cal"]["overall"]
    band = transition["medae_mib"]
    right.axhspan(-band, band, fc=SOFT_BLUE, label=f"±{band:.2f} MiB (Γ = 0)", zorder=1)
    right.axhline(0, color=CHARCOAL, ls="--", lw=.9)
    right.axvline(16, color=SLATE_GRAY, ls=":", lw=.85)
    for clip, color, linestyle, marker, target in [
        (408, SAGE_TEAL, "-", "o", (5.1, 35)), (227, TERRACOTTA, "-.", "^", (10.4, -72)),
    ]:
        job, stages = clips[clip]

        def gap(budget):
            mem = stage_mib(job, budget)
            return mem["qa_decode"] - mem["chunk_prefill"]

        budgets = np.arange(4000, 22001, 128)
        margins = [gap(b) for b in budgets]
        idx = next(i for i, value in enumerate(margins) if value >= 0)
        # Require a full eight-slot alignment cycle on the nonnegative side.
        budget_star = next(int(b) for b in range(int(budgets[idx - 1]), int(budgets[idx]) + 1)
                           if all(gap(b + residue) >= 0 for residue in range(8)))
        budgets = np.unique(np.r_[budgets, budget_star])
        right.plot(budgets / 1000, [gap(b) for b in budgets], color=color, ls=linestyle, label=f"{clip} pred.")
        right.scatter([budget_star / 1000], [0], marker="D", c=color, edgecolors="white", s=35, zorder=5)
        right.annotate(f"B*({clip}) = {budget_star/1000:.3f}K", xy=(budget_star/1000, 0),
                       xytext=(4.65, 13) if clip == 408 else (15.2, 54),
                       ha="left" if clip == 408 else "right", fontsize=9, color=color,
                       arrowprops={"arrowstyle": "-", "color": color, "lw": .85})
        observed = stages["qa_decode"]["peak_allocated_MiB"] - stages["chunk_prefill"]["peak_allocated_MiB"]
        right.scatter([16], [observed], c=color if clip == 408 else "white", edgecolors=color,
                      marker=marker, s=43, zorder=5, label=f"{clip} meas.")
        margin_label = f"{observed:+.2f}".replace("-", "−")
        right.annotate(f"{clip}: {margin_label}", xy=(16, observed), xytext=target, fontsize=9, color=color,
                       arrowprops={"arrowstyle": "->", "color": color, "lw": .85})
    right.set(xlim=(4, 22), ylim=(-120, 64), xticks=[4, 8, 12, 16, 20],
              xlabel="FIFO KV budget (K slots)", ylabel="QA decode − chunk prefill (MiB)")
    right.legend(loc="lower left", bbox_to_anchor=(-.04, 1.02), ncol=3, frameon=False,
                 columnspacing=.55, handletextpad=.30, handlelength=1.15)
    fig.text(.57, .972, "(b) 0.5B, F=16: clip flip at 16K", weight="bold", fontsize=10, va="top")
    for axis in (left, right):
        style_axes(axis)
    fig.align_xlabels([left, right])
    save(fig, "fig2_stage_crossover_mitigations.pdf")

    # Figure 3. Primary calibration in (a), original common bins in (b).
    fig, (left, middle, right) = plt.subplots(1, 3, figsize=(7.16, 3.04),
                                             gridspec_kw={"width_ratios": [1.35, 1.35, .95]})
    fig.subplots_adjust(left=.079, right=.983, top=.695, bottom=.275, wspace=.48)
    scores = round2["c2"]["gamma_modes"]["gamma_zero"]["cell_scores"]
    ledger = round2["c2"]["ledger"]
    subarms = [
        ("0.5b-f8-kv4000-all", "0.5B\nF8\n4K"), ("0.5b-f16-kv16000-all", "0.5B\nF16\n16K"),
        ("0.5b-f16-kv16000-native", "0.5B\nnative\n16K"), ("7b-f16-kv8000-all", "7B\n8K"),
        ("7b-f16-kv9500-all", "7B\n9.5K"),
    ]
    stage_styles = {
        "vision_tower": (SLATE_BLUE, "o", "VT"), "chunk_prefill": (TERRACOTTA, "s", "CP"),
        "qa_decode": (SAGE_TEAL, "^", "QD"),
    }
    for scale, span, shade in [("0.5b", (-.5, 2.5), SOFT_BLUE), ("7b", (2.5, 4.5), SOFT_AMBER)]:
        errors = [v["cal"]["signed_error_mib"] for cell, v in scores.items()
                  if ledger[cell]["cohort"] == "c2" and ledger[cell]["model"] == scale]
        low, high = np.quantile(errors, [.25, .75])
        style = {"edgecolor": MUTED_GRAY, "linewidth": .65, "hatch": "///"} if scale == "7b" else {}
        left.fill_between(span, low, high, facecolor=shade, zorder=0, **style)
    left.axhline(0, color=SLATE_GRAY, ls="--", lw=.85)
    for i, (suffix, _) in enumerate(subarms):
        group = sorted((cell for cell in scores if ledger[cell]["cohort"] == "c2"
                        and cell.split("-", 1)[1] == suffix),
                       key=lambda cell: scores[cell]["cal"]["signed_error_mib"])
        offsets_x = np.linspace(-.31, .31, len(group))
        for j, cell in enumerate(group):
            point = scores[cell]["cal"]
            color, marker, _ = stage_styles[ledger[cell]["measured_stage"]]
            left.scatter(i + offsets_x[(j * 7 + 3) % len(group)], point["signed_error_mib"],
                         marker=marker, s=23 if point["hit"] else 35,
                         facecolors=color if point["hit"] else "white", edgecolors=color,
                         linewidths=.5 if point["hit"] else 1.3, zorder=4 if point["hit"] else 6)
    left.set(xlim=(-.5, 4.5), ylim=(-58, 17), xticks=range(5),
             xticklabels=[title for _, title in subarms], ylabel="Cal. pred. − meas. (MiB)")
    left.legend(handles=[
        Line2D([], [], marker=mark, color=color, ls="None", ms=5, label=name)
        for color, mark, name in stage_styles.values()
    ] + [Line2D([], [], marker="o", mfc="white", mec=CHARCOAL, ls="None", ms=5, label="Hollow: miss"),
         Patch(fc=SOFT_BLUE, ec=SLATE_GRAY, label="Scale IQR")],
        loc="lower left", bbox_to_anchor=(-.15, 1.03), frameon=False, ncol=2,
        columnspacing=.55, handletextpad=.32, handlelength=1.1)
    left.set_xlabel("Shape = measured stage")
    fig.text(.065, .972, "(a) C2: signed errors (Γ = 0)", fontsize=10, weight="bold", va="top")

    bins = audit["c2"]["baseline_margin_bins"]
    keys = ["[0,10)", "[10,25)", "[25,50)", ">=50"]
    for name, color, marker, dx in [
        ("Heuristic", TERRACOTTA, "D", -.26), ("Clip-245 lookup", SLATE_GRAY, "x", -.13),
        ("Schedule-blind", PLUM, "^", 0), ("Ours Raw", MUTED_GRAY, "s", .13),
        ("Ours Cal", SLATE_BLUE, "o", .26),
    ]:
        fractions = [100 * bins[key]["hits"][name] / bins[key]["n"] for key in keys]
        middle.scatter(np.arange(4) + dx, fractions, marker=marker, color=color, s=29,
                       label={"Ours Raw": "Raw", "Ours Cal": "Cal."}.get(name, name), zorder=4)
    middle.set(xlim=(-.5, 3.5), ylim=(0, 108), yticks=[0, 25, 50, 75, 100], xticks=range(4),
               xticklabels=["0–10\n(30)", "10–25\n(14)", "25–50\n(5)", "≥50\n(23)"],
               xlabel="Legacy cal. margin (MiB)", ylabel="Stage accuracy (%)")
    middle.legend(loc="lower left", bbox_to_anchor=(-.13, 1.03), ncol=2, frameon=False,
                  columnspacing=.46, handletextpad=.2, handlelength=1.0)
    fig.text(.367, .972, r"(b) Margin bins (post-hoc, cal. $\Delta_{1,2}$)",
             fontsize=10, weight="bold", va="top")

    flips = lock["c2_unseen_generalization"]["frozen_transfer_analysis"]["controlled_schedule_flip_summary"]["rows"]
    for clip, color, dx, line, marker in [
        (245, CHARCOAL, -.08, "-", "o"), (408, SLATE_BLUE, .08, "-.", "^"),
    ]:
        by_stage = {r["cell"].split("-")[-1]: r for r in flips if f"-{clip}-" in r["cell"]}
        values = [by_stage[s]["measured_peak_mib"] for s in ("cp", "qd")]
        right.plot([dx, 1 + dx], values, color=color, ls=line, marker=marker, label=f"Meas. {clip}")
        if clip == 245:
            right.plot([0, 1], [by_stage[s]["cal_pred_mib"] for s in ("cp", "qd")],
                       color=SLATE_GRAY, ls="--", marker="s", mfc="white", label="Cal. pred.")
    right.set(xlim=(-.33, 1.35), ylim=(2365, 2505), yticks=[2390, 2440, 2490], xticks=[0, 1],
              xticklabels=["CP sched.\n(Q=11)", "QD sched.\n(Q=161)"], ylabel="Peak alloc. (MiB)")
    right.legend(loc="lower left", bbox_to_anchor=(-.08, 1.03), ncol=1, frameon=False,
                 handlelength=1.5, handletextpad=.4)
    fig.text(.783, .972, "(c) (t, Q) switches", fontsize=10, weight="bold", va="top")
    for axis in (left, middle, right):
        style_axes(axis)
    save(fig, "fig3_c2_generalization.pdf")

    # Figure 4. A vertical connector pairs measured allocation and reservation.
    c3 = lock["c3_oom_allocator"]
    distinct = {}
    for row in c3["rows"]:
        distinct.setdefault((row["target_capacity_gib"], row["cell"], row["allocator_conf"]), row)
    fig, axes = plt.subplots(1, 2, figsize=(7.16, 2.76))
    fig.subplots_adjust(left=.084, right=.987, top=.68, bottom=.22, wspace=.27)
    for ax, cap, limits, ticks in zip(axes, (16, 24), ((15.45, 16.56), (20.0, 25.55)),
                                      ([15.5, 15.75, 16, 16.25, 16.5], [20, 21, 22, 23, 24, 25])):
        cells = sorted({cell for pool, cell, _ in distinct if pool == cap},
                       key=lambda c: (c.endswith("native"), distinct[cap, c, "default"]["budget"]))
        usable = c3["effective_usable_caps_mib"][f"{cap}g"] / 1024
        ax.axhspan(usable, cap, color=SOFT_AMBER, zorder=0)
        ax.axhline(cap, color=CHARCOAL, lw=1.05)
        ax.axhline(usable, color=SLATE_BLUE, ls="--", lw=1.05)
        ax.text(.03, .89, f"C usable: {usable:.2f} GiB", transform=ax.transAxes,
                ha="left", va="center", color=SLATE_BLUE, fontsize=9, zorder=7)
        labels = []
        for i, cell in enumerate(cells):
            default = distinct[cap, cell, "default"]
            budget = default["budget"]
            labels.append(f"{budget/1000:g}K" if budget >= 1000 else str(budget))
            labels[-1] += "\nnat." if default["arm"] == "native" else "\nall"
            predicted = default["cal_peak_mib"] / 1024
            if predicted > limits[1]:
                ax.annotate(f"{predicted:.2f}", xy=(i, limits[1] - .025),
                           xytext=(i, limits[1] - .24), ha="center", fontsize=9, color=SLATE_BLUE,
                           arrowprops={"arrowstyle": "->", "color": SLATE_BLUE, "lw": 1})
            else:
                ax.scatter(i - .28, predicted, marker="D", color=SLATE_BLUE, s=24, zorder=5)
            for dx, allocator, color, marker in [
                (0, "default", TERRACOTTA, "s"), (.27, "expandable_segments:True", SAGE_TEAL, "o"),
            ]:
                row = distinct[cap, cell, allocator]
                reserved = row["peak_reserved_mib"] / 1024
                if row["status"] == "ok":
                    allocated = row["peak_allocated_mib"] / 1024
                    ax.vlines(i + dx, allocated, reserved, color=color, lw=1.15, zorder=3)
                    ax.scatter(i + dx, allocated, marker=marker, s=32, facecolors="white",
                               edgecolors=color, linewidths=1.15, zorder=5)
                    ax.scatter(i + dx, reserved, marker=marker, s=23, facecolors=color,
                               edgecolors=color, linewidths=1, zorder=4)
                else:
                    ax.scatter(i + dx, reserved, marker="x" if dx == 0 else "+", s=31, c=color, lw=1.25, zorder=5)
        ax.set(xlim=(-.55, len(cells)-.44), ylim=limits, yticks=ticks,
               xticks=range(len(cells)), xticklabels=labels, ylabel="Absolute memory (GiB)",
               xlabel="KV budget and arm")
        ax.set_title(f"({'a' if cap == 16 else 'b'}) {cap} GiB pool (7B, F=16)")
        style_axes(ax)
    handles = [
        Line2D([], [], ls="None", marker="D", color=SLATE_BLUE, label="Alloc. prediction"),
        Line2D([], [], ls="None", marker="s", color=TERRACOTTA, label="Default"),
        Line2D([], [], ls="None", marker="o", color=SAGE_TEAL, label="Expandable"),
        Line2D([], [], ls="None", marker="x", color=TERRACOTTA, label="Default OOM res."),
        Line2D([], [], ls="None", marker="+", color=SAGE_TEAL, label="Expandable OOM res."),
        Line2D([], [], ls="None", marker="o", mfc="white", color=CHARCOAL, label="Passing allocation"),
        Line2D([], [], ls="None", marker="o", color=CHARCOAL, label="Passing reservation"),
    ]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(.51, .991), ncol=4,
               frameon=False, handlelength=1.3, handletextpad=.3, columnspacing=.9)
    save(fig, "fig4_c3_oom_allocator.pdf")

    # Figure 5. The retrospective and prospective panels retain separate estimands.
    c1 = lock["c1_modern_runtime"]["post_hoc_457_lifecycle_diff"]["rows"]
    c4 = lock["c4_internvl"]["post_hoc_457_lifecycle_diff"]["rows"]
    fig = plt.figure(figsize=(7.16, 2.72))
    left = fig.add_axes([.095, .25, .41, .51])
    right = fig.add_axes([.675, .25, .30, .51])
    left.axhline(0, color=SLATE_GRAY, ls="--", lw=.8)
    pos = 0.0
    ticks, names = [], []
    for label, model, rows in [
        ("C1\nOV-0.5B", "0.5b", c1), ("C1\nOV-7B", "7b", c1),
        ("C4\nIV3-1B", "1b", c4), ("C4\nIV3-8B", "8b", c4),
    ]:
        subset = sorted((r for r in rows if f"-{model}-" in r["cell"]),
                        key=lambda r: r["naive_raw_pred_mib"] - r["measured_peak_mib"])
        ticks.append(pos + (len(subset) - 1) / 2)
        names.append(f"{label}\n({len(subset)})")
        for r in subset:
            raw = r["naive_raw_pred_mib"] - r["measured_peak_mib"]
            adjusted = r["adj_pred_mib"] - r["measured_peak_mib"]
            left.plot([pos, pos], [raw, adjusted], color=GRID_GRAY, lw=.9, zorder=2)
            left.scatter(pos, raw, marker="s", s=25, fc="white", ec=TERRACOTTA, lw=1.1, zorder=3)
            left.scatter(pos, adjusted, marker="o", s=17, color=SAGE_TEAL, ec="white", lw=.35, zorder=4)
            pos += 1
        pos += .65
    left.set(xlim=(-.7, pos-.3), ylim=(-1120, 5600), xticks=ticks, xticklabels=names,
             yticks=[-1000, 0, 1000, 2000, 3000, 4000], ylabel="Pred. − meas. (MiB)")
    fig.text(.078, .973, "(a) C1/C4: all 26 signed errors", fontsize=10, weight="bold", va="top")
    fig.legend(handles=[
        Line2D([], [], marker="s", ls="None", mfc="white", mec=TERRACOTTA, label="4.45 raw"),
        Line2D([], [], marker="o", ls="None", color=SAGE_TEAL, label="4.57.1 retrosp. diff"),
    ], loc="upper left", bbox_to_anchor=(.068, .908), ncol=2, frameon=False,
       handlelength=1.0, handletextpad=.35, columnspacing=.8)
    metrics = part3["g4_modern_prospective"]["prospective"]["ablation_metrics"]["all"]
    keys = ["legacy_445", "rotary_only", "vision_only", "cast_only", "cache_only", "full_4571"]
    labels = ["Legacy", "Rotary", "Vision", "Cast", "Cache", "Full"]
    tick_labels = [f"{name} {100*metrics[key]['cal']['accuracy']:.1f}%" for name, key in zip(labels, keys)]
    med = [metrics[key]["cal"]["medae_mib"] for key in keys]
    full_minus_vision = audit["g4"]["factorial_metrics"]["all"]["full_minus_vision"]["cal"]
    p1 = round2["g4"]["trace_intercept_sensitivity"]["p1"]["cal"]
    tick_labels += ["Full − Vision", "+ P1 (post-hoc)"]
    med += [full_minus_vision["median_ae_mib"], p1["medae_mib"]]
    levels = np.arange(len(med))
    bars = right.barh(levels, med, height=.64,
                      color=[SOFT_BLUE]*5+[SAGE_TEAL, SOFT_AMBER, SOFT_PLUM],
                      edgecolor=SLATE_GRAY, linewidth=.75)
    bars[6].set_hatch("\\\\")
    bars[7].set_hatch("xx")
    for y, value in zip(levels, med):
        value_label = f"{value:.2f}"
        if y >= len(keys):
            score = (full_minus_vision, p1)[y - len(keys)]
            value_label += f" ({score['hits']}/{score['n']})"
        right.text(value+18, y, value_label, va="center", color=CHARCOAL, fontsize=9)
    right.set(yticks=levels, yticklabels=tick_labels,
              xlim=(0, 1150), xticks=[0, 400, 800], xlabel="Cal. MedAE (MiB)")
    right.invert_yaxis()
    fig.text(.58, .973, "(b) G4 prospective and post-hoc", fontsize=10, weight="bold", va="top")
    fig.text(.58, .902, "Cal. configs: Full 15/16, Cache 16/16", fontsize=9, va="top")
    style_axes(left)
    style_axes(right, grid_axis="none")
    hatch_bar(right, bars[4], spacing_pt=4.5, color=SLATE_GRAY)
    save(fig, "fig5_c1_c4_runtime_arch.pdf")
    return paths


def main() -> None:
    parser = argparse.ArgumentParser(description="Build IEEE TCSVT figures and booktabs tables.")
    parser.add_argument(
        "--skip-drawio",
        action="store_true",
        help="Preserve pre-exported fig1_lifecycle_overview.pdf instead of re-exporting via Draw.io.",
    )
    parser.add_argument(
        "--main-figures-only",
        action="store_true",
        help="Render the main figures from the locks.",
    )
    parser.add_argument("--preserve-fig1", action="store_true",
                        help="Leave Figure 1 untouched when rendering with --main-figures-only.")
    args = parser.parse_args()
    if args.main_figures_only:
        lock = json.loads(LOCK_PATH.read_text(encoding="utf-8"))
        for path in build_round_two_main_figures(lock, preserve_fig1=args.preserve_fig1):
            print(path.relative_to(TCSVT_DIR))
        return

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    TAB_DIR.mkdir(parents=True, exist_ok=True)
    SUPP_DIR.mkdir(parents=True, exist_ok=True)

    lock = json.loads(LOCK_PATH.read_text(encoding="utf-8"))
    figs = [
        build_fig1(skip_drawio=args.skip_drawio),
        build_fig2(),
        build_fig3(),
        build_fig4(),
        build_fig5(),
        build_supp_fig1(),
        build_orcid_icon(),
    ]
    tabs = write_tables(lock)
    print(f"Generated/verified {len(figs)} figures and {len(tabs)} tables:")
    for p in [*figs, *tabs]:
        print(" ", p.relative_to(TCSVT_DIR))


if __name__ == "__main__":
    main()
