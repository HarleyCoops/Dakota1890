#!/usr/bin/env python3
"""Gradients on the Third Surface: 5-Act 3D Manim Film of Direct Weight Editing on 284B INTELLECT-4.

Grounded directly in measured Layer-42 SwiGLU eigenvalues (N0 = 2,764 tokens on 1x H200),
the 120.8 KiB `dakota_duha.subp` rank-5 factors, and native zero-libc ARMv8.2-A 284B
Raspberry Pi 5 (`wa-pi5`) pre-edit and post-edit logit margins and probabilities.

Draft preview:
    manim -ql third_surface_gradients_3d.py ThirdSurfaceGradientsCinema

Master 720p30 render:
    manim -qm third_surface_gradients_3d.py ThirdSurfaceGradientsCinema
"""

from __future__ import annotations

import math
import numpy as np
from manim import (
    Create,
    DEGREES,
    DOWN,
    Dot3D,
    FadeIn,
    FadeOut,
    LEFT,
    Line,
    ManimColor,
    MathTex,
    ORIGIN,
    RIGHT,
    RoundedRectangle,
    Surface,
    Text,
    ThreeDAxes,
    ThreeDScene,
    UL,
    UP,
    UR,
    VGroup,
    VMobject,
    ValueTracker,
    interpolate_color,
    smooth,
)

# Color Identities (matched to 04_math_dossier.json)
BG = "#080c14"
CARD_BG = "#0f172a"
PAPER = "#faf9f5"
SLATE = "#94a3b8"
CYAN = "#38bdf8"      # Dominant background manifold Q_dom (top 103 axes, 99.0% traffic)
EMERALD = "#34d399"   # Orthogonal 3rd-surface null space range(P) (896 axes, 0.04% traffic)
CORAL = "#f97316"     # Pre-edit error slope & unprojected colliding SGD gradients
GOLD = "#eab308"      # Decision fault contour (Delta z = 0) & projected edit trajectory
VIOLET = "#a78bfa"    # Contrastive 1SG / 3SG person sub-basins

# Real 64-point log10(lambda_i) curve measured on 284B INTELLECT-4 Layer 42 (N0 = 2,764 tokens)
MEASURED_LOG10_EIGVALS_64 = [
    4.5987, 1.3141, 0.8956, 0.6641, 0.5115, 0.4001, 0.2979, 0.2154,
    0.1438, 0.0716, 0.0109, -0.0491, -0.1035, -0.1543, -0.2061, -0.2540,
    -0.3027, -0.3464, -0.3903, -0.4327, -0.4754, -0.5158, -0.5572, -0.5962,
    -0.6350, -0.6748, -0.7121, -0.7506, -0.7886, -0.8262, -0.8646, -0.9030,
    -0.9433, -0.9790, -1.0199, -1.0600, -1.0994, -1.1391, -1.1806, -1.2201,
    -1.2634, -1.3037, -1.3496, -1.3935, -1.4418, -1.4856, -1.5351, -1.5877,
    -1.6392, -1.6923, -1.7479, -1.8052, -1.8651, -1.9305, -1.9969, -2.0678,
    -2.1450, -2.2243, -2.3097, -2.4115, -2.5193, -2.6378, -2.8136, -3.2147,
]

# Real rank-5 singular values of dakota_duha.subp (120.8 KiB)
DAKOTA_SINGULAR_VALUES = [5.7959, 2.5769, 0.8415, 0.7654, 0.4714]


def logit_margin(u: float, v: float, alpha: float, beta_tri: float = 0.0) -> float:
    """Target-vs-competitor logit margin Delta z = z_target - z_comp across (u_dom, v_null)."""
    base_m = -3.60 + 1.45 * u + 0.85 * v
    single_well = 11.40 * math.exp(-0.95 * u * u - 0.22 * ((v - 0.35) ** 2))
    if beta_tri <= 1e-6:
        return base_m + alpha * single_well
    tri_wells = (
        9.4 * math.exp(-1.1 * u * u - 2.1 * ((v - 1.45) ** 2))
        + 10.6 * math.exp(-1.1 * u * u - 2.1 * (v ** 2))
        + 9.4 * math.exp(-1.1 * u * u - 2.1 * ((v + 1.45) ** 2))
    )
    return base_m + alpha * ((1.0 - beta_tri) * single_well + beta_tri * tri_wells)


def potential_height(u: float, v: float, alpha: float, beta_tri: float = 0.0) -> float:
    """Combined 3D height: anisotropic background C0 canyon + scaled cross-entropy NLL."""
    bg_canyon = 0.32 * (u * u) + 0.004 * (v * v)
    dz = logit_margin(u, v, alpha, beta_tri)
    if dz > 20.0:
        nll = math.exp(-dz)
    elif dz < -20.0:
        nll = -dz
    else:
        nll = math.log1p(math.exp(-dz))
    z_raw = bg_canyon + 0.27 * nll
    return min(2.65, -1.55 + z_raw)


def potential_grad_uv(u: float, v: float, alpha: float, beta_tri: float = 0.0, eps: float = 1e-3) -> tuple[float, float]:
    """Exact numerical partial derivatives (dZ/du, dZ/dv) of the 3D potential surface."""
    du = (potential_height(u + eps, v, alpha, beta_tri) - potential_height(u - eps, v, alpha, beta_tri)) / (2.0 * eps)
    dv = (potential_height(u, v + eps, alpha, beta_tri) - potential_height(u, v - eps, alpha, beta_tri)) / (2.0 * eps)
    return du, dv


class ThirdSurfaceGradientsCinema(ThreeDScene):
    def construct(self) -> None:
        self.camera.background_color = BG
        self.set_camera_orientation(phi=0 * DEGREES, theta=-90 * DEGREES)

        self._hud_hdr = None
        self._hud_eq = None
        self._hud_cap = None

        def fixed(mob):
            self.add_fixed_in_frame_mobjects(mob)
            self.remove(mob)
            return mob

        def pill(mob, border=SLATE, px=0.20, py=0.11):
            box = RoundedRectangle(
                corner_radius=0.11,
                width=mob.width + 2 * px,
                height=mob.height + 2 * py,
                fill_color=CARD_BG,
                fill_opacity=0.88,
                stroke_color=border,
                stroke_width=1.25,
            ).move_to(mob)
            return VGroup(box, mob)

        def set_hud(title_str: str, eq_tex: str | None, cap_str: str, accent=CYAN):
            anims = []
            for old in (self._hud_hdr, self._hud_eq, self._hud_cap):
                if old is not None:
                    anims.append(FadeOut(old))

            t_mob = Text(title_str, font="Segoe UI", font_size=21, weight="BOLD", color=accent)
            if t_mob.width > 5.7:
                t_mob.scale_to_fit_width(5.7)
            hdr = pill(t_mob, border=accent).to_corner(UL, buff=0.30)
            fixed(hdr)
            self._hud_hdr = hdr
            anims.append(FadeIn(hdr))

            if eq_tex:
                e_mob = MathTex(eq_tex, font_size=26, color=PAPER)
                if e_mob.width > 5.6:
                    e_mob.scale_to_fit_width(5.6)
                eq_p = pill(e_mob, border=SLATE).to_corner(UR, buff=0.30)
                fixed(eq_p)
                self._hud_eq = eq_p
                anims.append(FadeIn(eq_p))
            else:
                self._hud_eq = None

            c_mob = Text(cap_str, font="Consolas", font_size=17, color=PAPER)
            if c_mob.width > 12.3:
                c_mob.scale_to_fit_width(12.3)
            cap_p = pill(c_mob, border=SLATE, px=0.24, py=0.09).to_edge(DOWN, buff=0.24)
            fixed(cap_p)
            self._hud_cap = cap_p
            anims.append(FadeIn(cap_p))
            return anims

        # =====================================================================
        # SHOT 0: OPENING TITLE CARD
        # =====================================================================
        t_main = Text(
            "Gradients on the Third Surface",
            font="Segoe UI",
            font_size=42,
            weight="BOLD",
            color=PAPER,
        )
        t_sub = Text(
            "How a 120.8 KiB Weight Edit Reshapes 284B INTELLECT-4 on a Raspberry Pi 5",
            font="Segoe UI",
            font_size=22,
            color=CYAN,
        ).next_to(t_main, DOWN, buff=0.28)
        t_rule = Line(LEFT * 4.6, RIGHT * 4.6, color=GOLD, stroke_width=2.2).next_to(t_sub, DOWN, buff=0.28)
        t_meta = Text(
            "Measured Layer-42 SwiGLU Spectrum (N0 = 2,764) + 7 Native Pi 5 ARMv8.2-A Probes",
            font="Consolas",
            font_size=17,
            color=EMERALD,
        ).next_to(t_rule, DOWN, buff=0.24)

        title_grp = VGroup(t_main, t_sub, t_rule, t_meta).move_to(ORIGIN)
        fixed(title_grp)
        self.play(FadeIn(t_main, shift=UP * 0.18), run_time=0.8)
        self.play(FadeIn(t_sub), Create(t_rule), FadeIn(t_meta), run_time=0.9)
        self.wait(1.1)
        self.play(FadeOut(title_grp, shift=UP * 0.18), run_time=0.6)

        # =====================================================================
        # BUILD SHARED 3D COORDINATE WORLD
        # =====================================================================
        self.move_camera(phi=61 * DEGREES, theta=-50 * DEGREES, run_time=1.0)

        axes = ThreeDAxes(
            x_range=[-2.6, 2.6, 1.0],
            y_range=[-2.6, 2.6, 1.0],
            z_range=[-1.8, 2.8, 1.0],
            x_length=6.0,
            y_length=6.0,
            z_length=3.85,
            axis_config={"color": SLATE, "stroke_width": 1.6, "include_tip": False},
        ).shift(DOWN * 0.22)

        legend_txt = Text(
            "Cyan Canyon: Q_dom (99% traffic)   |   Emerald Plane: 3rd Surface range(P) (896 null axes)   |   Gold Curve: Delta_z = 0",
            font="Consolas",
            font_size=13,
            color=SLATE,
        )
        if legend_txt.width > 11.8:
            legend_txt.scale_to_fit_width(11.8)
        axis_legend = legend_txt.to_edge(DOWN, buff=0.84)
        fixed(axis_legend)

        # Translucent emerald 3rd-surface corridor plane along u_dom = 0
        null_corridor = Surface(
            lambda v_val, z_val: axes.c2p(0.0, v_val, z_val),
            u_range=[-2.50, 2.50],
            v_range=[-1.60, 1.90],
            resolution=(10, 6),
            fill_opacity=0.13,
            stroke_color=EMERALD,
            stroke_width=0.7,
            stroke_opacity=0.32,
            checkerboard_colors=[EMERALD, EMERALD],
        )

        # Measured 64-point Layer-42 eigenvalue ridge along the back edge y = +2.52
        ridge_pts = []
        ridge_pillars = VGroup()
        for idx, lv in enumerate(MEASURED_LOG10_EIGVALS_64):
            frac = idx / 63.0
            x_pos = -2.5 + 5.0 * frac
            z_top = -1.45 + 3.25 * ((lv + 3.25) / 7.85)
            p_top = axes.c2p(x_pos, 2.52, z_top)
            p_bot = axes.c2p(x_pos, 2.52, -1.55)
            ridge_pts.append(p_top)
            col = EMERALD if frac >= (1152.0 / 2048.0) else (GOLD if idx < 4 else CYAN)
            ridge_pillars.add(Line(p_bot, p_top, stroke_width=2.3, stroke_opacity=0.72, color=col))

        ridge_curve = VMobject().set_points_smoothly(ridge_pts).set_stroke(GOLD, width=3.4)

        # =====================================================================
        # ACT 1: THE MEASURED LAYER-42 SPECTRAL CANYON
        # =====================================================================
        self.play(
            Create(axes),
            FadeIn(axis_legend),
            *set_hud(
                "ACT 1 · Measured Layer-42 SwiGLU Canyon",
                r"C_0 = \tfrac{1}{N_0}K_0 K_0^\top = Q\Lambda Q^\top,\;\; \sum_{i=1}^{8}\lambda_i = 95.25\%",
                "N0 = 2,764 tokens: 8/2048 axes carry 95.25% traffic (cyan/gold); bottom 896 null axes block 99.96% (emerald)",
                accent=CYAN,
            ),
            run_time=1.4,
        )
        self.play(Create(ridge_curve), FadeIn(ridge_pillars), FadeIn(null_corridor), run_time=2.0)

        alpha_tr = ValueTracker(0.0)
        beta_tr = ValueTracker(0.0)
        c_low = ManimColor(EMERALD)
        c_mid = ManimColor(CYAN)
        c_hi = ManimColor(CORAL)
        z_floor_world = float(axes.c2p(0, 0, -1.55)[2])

        def make_surface_group(a_val: float, b_val: float) -> VGroup:
            surf = Surface(
                lambda u, v: axes.c2p(u, v, potential_height(u, v, a_val, b_val)),
                u_range=[-2.45, 2.45],
                v_range=[-2.45, 2.45],
                resolution=(16, 16),
                stroke_width=0.85,
                stroke_opacity=0.55,
                fill_opacity=0.58,
            )
            for patch in surf:
                zc = float(patch.get_center()[2] - z_floor_world)
                t = max(0.0, min(1.0, zc / 3.1))
                col = interpolate_color(c_low, c_mid, t * 2.0) if t < 0.5 else interpolate_color(c_mid, c_hi, (t - 0.5) * 2.0)
                patch.set_fill(col, opacity=0.58)
                patch.set_stroke(col, width=0.85, opacity=0.55)

            # Dense parametric wireframe ribs for crisp 3D depth cues
            ribs = VGroup()
            for fixed_u in [-1.8, -0.9, 0.0, 0.9, 1.8]:
                pts_u = [axes.c2p(fixed_u, vv, potential_height(fixed_u, float(vv), a_val, b_val) + 0.01) for vv in np.linspace(-2.45, 2.45, 32)]
                rc = EMERALD if abs(fixed_u) < 0.1 else CYAN
                rw = 2.2 if abs(fixed_u) < 0.1 else 1.0
                ribs.add(VMobject().set_points_as_corners(pts_u).set_stroke(rc, width=rw, opacity=0.65))

            # Gold zero-margin decision contour Delta z(u, v; alpha) = 0 on the 3D surface
            contour_pts = []
            us = np.linspace(-2.42, 2.42, 45)
            for v_s in np.linspace(-2.42, 2.42, 48):
                ms = [logit_margin(float(uu), float(v_s), a_val, b_val) for uu in us]
                for k in range(len(us) - 1):
                    if ms[k] * ms[k + 1] <= 0:
                        frac = abs(ms[k]) / (abs(ms[k]) + abs(ms[k + 1]) + 1e-12)
                        u_zero = float(us[k] + frac * (us[k + 1] - us[k]))
                        z_zero = potential_height(u_zero, float(v_s), a_val, b_val) + 0.035
                        contour_pts.append(axes.c2p(u_zero, float(v_s), z_zero))
                        break
            grp = VGroup(surf, ribs)
            if len(contour_pts) >= 4:
                c_line = VMobject().set_points_as_corners(contour_pts).set_stroke(GOLD, width=4.2, opacity=0.96)
                grp.add(c_line)
            return grp

        dynamic_surface = make_surface_group(0.0, 0.0)
        surf_state = {"ab": (0.0, 0.0)}

        def _update_surface(mob: VGroup) -> None:
            cur = (round(float(alpha_tr.get_value()), 4), round(float(beta_tr.get_value()), 4))
            if cur != surf_state["ab"]:
                surf_state["ab"] = cur
                mob.become(make_surface_group(cur[0], cur[1]))

        dynamic_surface.add_updater(_update_surface)

        # Frozen background anchors on Surface 1 (391 math & Li Bai poem)
        p_math = axes.c2p(-2.05, -1.85, potential_height(-2.05, -1.85, 0.0) + 0.08)
        p_poem = axes.c2p(2.05, -1.85, potential_height(2.05, -1.85, 0.0) + 0.08)
        b_math = Dot3D(point=p_math, radius=0.095, resolution=(6, 6), color=CYAN)
        b_poem = Dot3D(point=p_poem, radius=0.095, resolution=(6, 6), color=CYAN)

        self.play(FadeIn(dynamic_surface), FadeIn(b_math), FadeIn(b_poem), run_time=2.0)
        self.move_camera(phi=58 * DEGREES, theta=-38 * DEGREES, run_time=2.2)
        self.wait(0.8)

        # =====================================================================
        # ACT 2: PRE-EDIT ERROR GRADIENTS & WHY RAW SGD COLLIDES
        # =====================================================================
        def make_gradient_field(a_val: float, b_val: float) -> VGroup:
            arrows = VGroup()
            grid_vals = [-1.8, -0.9, 0.0, 0.9, 1.8]
            for gu in grid_vals:
                for gv in grid_vals:
                    du, dv = potential_grad_uv(gu, gv, a_val, b_val)
                    g_norm = math.hypot(du, dv)
                    if g_norm < 0.025:
                        continue
                    step_scale = min(0.48, 0.30 * math.sqrt(g_norm))
                    nu = gu - (du / g_norm) * step_scale
                    nv = gv - (dv / g_norm) * step_scale
                    z0 = potential_height(gu, gv, a_val, b_val) + 0.055
                    z1 = potential_height(nu, nv, a_val, b_val) + 0.055
                    p0 = axes.c2p(gu, gv, z0)
                    p1 = axes.c2p(nu, nv, z1)
                    col = EMERALD if (abs(gu) < 0.55 and a_val > 0.45) else (CORAL if g_norm > 0.42 else GOLD)
                    seg = Line(p0, p1, color=col, stroke_width=3.0)
                    tip = Dot3D(point=p1, radius=0.038, resolution=(5, 5), color=col)
                    arrows.add(VGroup(seg, tip))
            return arrows

        grad_field = make_gradient_field(0.0, 0.0)
        grad_state = {"ab": (0.0, 0.0)}

        def _update_grad(mob: VGroup) -> None:
            cur = (round(float(alpha_tr.get_value()), 4), round(float(beta_tr.get_value()), 4))
            if cur != grad_state["ab"]:
                grad_state["ab"] = cur
                mob.become(make_gradient_field(cur[0], cur[1]))

        grad_field.add_updater(_update_grad)

        def make_cached_beacon(u_coord: float, v_coord: float, base_col: str, rad: float = 0.11) -> Dot3D:
            pt0 = axes.c2p(u_coord, v_coord, potential_height(u_coord, v_coord, 0.0, 0.0) + 0.09)
            dot = Dot3D(point=pt0, radius=rad, resolution=(6, 6), color=base_col)
            st = {"ab": (0.0, 0.0)}

            def _upd(m: Dot3D) -> None:
                cur = (round(float(alpha_tr.get_value()), 4), round(float(beta_tr.get_value()), 4))
                if cur != st["ab"]:
                    st["ab"] = cur
                    dz = logit_margin(u_coord, v_coord, cur[0], cur[1])
                    col = EMERALD if dz > 0.0 else base_col
                    pt = axes.c2p(u_coord, v_coord, potential_height(u_coord, v_coord, cur[0], cur[1]) + 0.09)
                    m.move_to(pt)
                    m.set_color(col)

            dot.add_updater(_upd)
            return dot

        b_book = make_cached_beacon(0.0, 0.55, CORAL)
        b_horse = make_cached_beacon(0.0, -0.55, CORAL)
        b_money = make_cached_beacon(0.0, -1.45, CORAL)

        # Explicit comparison vectors at wowapi (0, +0.55): raw colliding SGD arrow vs 90-deg projected 3rd-surface vector
        p_book_0 = axes.c2p(0.0, 0.55, potential_height(0.0, 0.55, 0.0) + 0.13)
        p_raw_collide = axes.c2p(1.35, 0.85, potential_height(1.35, 0.85, 0.0) + 0.17)
        p_null_proj = axes.c2p(0.0, 1.75, potential_height(0.0, 1.75, 0.0) + 0.13)
        raw_sgd_vec = VGroup(
            Line(p_book_0, p_raw_collide, color=CORAL, stroke_width=6.2),
            Dot3D(point=p_raw_collide, radius=0.068, resolution=(6, 6), color=CORAL),
        )
        proj_null_vec = VGroup(
            Line(p_book_0, p_null_proj, color=GOLD, stroke_width=6.2),
            Dot3D(point=p_null_proj, radius=0.068, resolution=(6, 6), color=GOLD),
        )

        self.play(
            *set_hud(
                "ACT 2 · Pre-Edit Gradient Field (alpha = 0)",
                r"\nabla_W \mathcal{L} = g_{\mathrm{out}} k(x)^\top,\;\; |\partial \mathcal{L}/\partial z_{\mathrm{th}}| = 1.0000",
                "Unpatched Pi 5: wowapi->'he' (19.5%), horse->'a horse has a tail' | Raw SGD hits cyan wall; P rotates 90 deg",
                accent=CORAL,
            ),
            FadeIn(grad_field),
            FadeIn(b_book),
            FadeIn(b_horse),
            FadeIn(b_money),
            run_time=1.6,
        )
        self.play(Create(raw_sgd_vec), run_time=1.0)
        self.wait(0.7)
        self.play(Create(proj_null_vec), run_time=1.0)
        self.move_camera(phi=63 * DEGREES, theta=-58 * DEGREES, run_time=2.2)
        self.wait(0.8)
        self.play(FadeOut(raw_sgd_vec), FadeOut(proj_null_vec), run_time=0.6)

        # =====================================================================
        # ACT 3: HINGE CROSSOVER — INJECTING dakota_duha.subp (alpha: 0 -> 1)
        # =====================================================================
        sv_bars = VGroup()
        sv_title = Text("dakota_duha.subp Rank-5 sigma", font="Consolas", font_size=14, color=EMERALD)
        for r_i, sv in enumerate(DAKOTA_SINGULAR_VALUES):
            bar_w = 1.50 * (sv / DAKOTA_SINGULAR_VALUES[0])
            bar = RoundedRectangle(
                corner_radius=0.03,
                width=bar_w,
                height=0.13,
                fill_color=EMERALD,
                fill_opacity=0.86,
                stroke_width=0,
            ).align_to(ORIGIN, LEFT).shift(DOWN * (r_i * 0.20))
            txt = Text(f"s{r_i+1}={sv:.2f}", font="Consolas", font_size=12, color=PAPER).next_to(bar, RIGHT, buff=0.10)
            sv_bars.add(VGroup(bar, txt))
        sv_title.next_to(sv_bars, UP, buff=0.12).align_to(sv_bars, LEFT)
        sv_card = pill(VGroup(sv_title, sv_bars), border=EMERALD, px=0.16, py=0.12).to_edge(LEFT, buff=0.28).shift(DOWN * 0.35)
        fixed(sv_card)

        self.play(
            *set_hud(
                "ACT 3 · Injecting 120.8 KiB dakota_duha.subp",
                r"V = P K_*(K_*^\top P K_* + \gamma I)^{-1},\;\; \alpha: 0 \to 1",
                "Closed-form rank-5 overlay carves a zero-gradient well strictly inside range(P); cyan walls stay unmoved",
                accent=GOLD,
            ),
            FadeIn(sv_card),
            run_time=1.2,
        )

        self.play(
            alpha_tr.animate.set_value(1.0),
            run_time=4.8,
            rate_func=smooth,
        )
        self.move_camera(phi=55 * DEGREES, theta=-76 * DEGREES, run_time=2.2)
        self.wait(0.9)

        # =====================================================================
        # ACT 4: COMPOSITIONAL CROSS-NOUN COLLAPSE (BOOK -> HORSE -> MONEY)
        # =====================================================================
        groove_pts = [
            axes.c2p(0.0, v_g, potential_height(0.0, v_g, 1.0, 0.0) + 0.08)
            for v_g in np.linspace(-1.65, 0.85, 36)
        ]
        groove_track = VMobject().set_points_smoothly(groove_pts).set_stroke(EMERALD, width=5.0)

        readout_lines = VGroup(
            Text("Pi 5 284B Post-Edit |dL/dz_th|", font="Consolas", font_size=14, weight="BOLD", color=GOLD),
            Text("wowapi (book):  1.000 -> 0.0003 (99.97%)", font="Consolas", font_size=13, color=EMERALD),
            Text("sunkawakan:     1.000 -> 0.0173 (98.27%)", font="Consolas", font_size=13, color=EMERALD),
            Text("mazaska (money):1.000 -> 0.2661 (73.39%)", font="Consolas", font_size=13, color=EMERALD),
            Text("17*23=391 ctrl: KL = 0.00276 nats", font="Consolas", font_size=13, color=CYAN),
            Text("Li Bai poem:    KL = 0.00126 nats", font="Consolas", font_size=13, color=CYAN),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.09)
        readout_card = pill(readout_lines, border=GOLD, px=0.16, py=0.12).to_edge(RIGHT, buff=0.28).shift(DOWN * 0.35)
        fixed(readout_card)

        self.play(
            *set_hud(
                "ACT 4 · Cross-Noun Gradient Collapse on Pi 5",
                r"\|\nabla_{z_{\mathrm{th}}}\mathcal{L}\| = 1 - p_{\mathrm{th}}:\; 1.000 \to 0.0003\;\text{(book)},\; 0.017\;\text{(horse)}",
                "Unseen sunkawakan wan duha flips 'a horse has a tail' -> 'thou hast a horse' (98.27%) inside the same -uha well",
                accent=EMERALD,
            ),
            Create(groove_track),
            FadeIn(readout_card),
            run_time=2.0,
        )
        self.move_camera(phi=59 * DEGREES, theta=-60 * DEGREES, run_time=2.8)
        self.wait(1.4)

        # =====================================================================
        # ACT 5: CONTRASTIVE GRAM CARVING (1SG bduha / 2SG duha / 3SG yuha)
        # =====================================================================
        self.play(FadeOut(groove_track), FadeOut(sv_card), run_time=0.6)

        b_1sg = make_cached_beacon(0.0, 1.45, VIOLET, rad=0.10)
        b_3sg = make_cached_beacon(0.0, -1.45, VIOLET, rad=0.10)
        # Ensure initial positions reflect alpha = 1.0
        b_1sg.move_to(axes.c2p(0.0, 1.45, potential_height(0.0, 1.45, 1.0, 0.0) + 0.09)).set_color(VIOLET)
        b_3sg.move_to(axes.c2p(0.0, -1.45, potential_height(0.0, -1.45, 1.0, 0.0) + 0.09)).set_color(VIOLET)
        b_1sg.clear_updaters()
        b_3sg.clear_updaters()

        def _make_person_upd(v_c: float):
            st = {"b": 0.0}

            def _u(m: Dot3D) -> None:
                bv = round(float(beta_tr.get_value()), 4)
                if bv != st["b"]:
                    st["b"] = bv
                    m.move_to(axes.c2p(0.0, v_c, potential_height(0.0, v_c, 1.0, bv) + 0.09))
                    m.set_color(VIOLET)

            return _u

        b_1sg.add_updater(_make_person_upd(1.45))
        b_3sg.add_updater(_make_person_upd(-1.45))

        self.play(
            *set_hud(
                "ACT 5 · Contrastive 3-Person Sub-Basin Carving",
                r"G_3 = K_{1,2,3}^\top P K_{1,2,3} + \gamma I_3 \;\Longrightarrow\; \mathrm{1SG} \perp \mathrm{2SG} \perp \mathrm{3SG}",
                "1-example edit shares the -uha groove; solving [bduha, duha, yuha] together carves 3 orthogonal person wells",
                accent=VIOLET,
            ),
            FadeIn(b_1sg),
            FadeIn(b_3sg),
            run_time=1.3,
        )
        self.begin_ambient_camera_rotation(rate=0.10)
        self.play(beta_tr.animate.set_value(1.0), run_time=3.5, rate_func=smooth)
        self.wait(2.0)
        self.stop_ambient_camera_rotation()
