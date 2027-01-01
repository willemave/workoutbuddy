"""Bake reviewed exercise variants from named motion paths."""

import json
from pathlib import Path
import re

from arm_lifts import add_arms
from arm_sweeps import add_shoulder
from assisted_legs import add_assisted
from back_line import add_extension
from ball_burpee import add_ball_burpee
from ball_planks import add_ball_plank
from ball_slams import add_ball_slam
from ball_throws import add_throw
from bar_presses import add_bar_press
from bar_rack import add_rack
from barbells import add_barbell
from bear_kicks import add_kick
from bell_drills import add_drill
from bell_hinges import add_hinge
from bell_lifts import add_bell_lift
from bell_presses import add_bell_press
from band_steps import add_band_step
from bench import add_prone
from boat import add_balance
from box_jumps import add_box_jump
from blast_off import add_blast
from braced_lifts import add_braced
from burpees import add_burpee
from carries import add_carry
from chops import add_chop
from climbers import add_climber
from crab import add_crab
from crawling import add_crawl
from cross_curls import add_curls
from curl_targets import add_targeted
from curtsies import add_curtsy
from cycling import add_fan
from diagonals import add_diagonal_lift
from dips import add_dip
from dumbbell_support import add_dumbbell_support
from dumbbell_snatches import add_snatch
from floor_pushes import add_floor_push
from get_ups import add_diagonal, add_get_up, add_turkish
from glute_bridges import add_glute
from hand_bands import add_hand_band
from hand_bridges import add_hand_bridge
from halos import add_halo
from heel_curls import add_heel
from hip_thrusts import add_thrust
from hollow import add_hollow
from grounded_jacks import add_grounded_jack
from hops import add_hops
from jackknives import add_jackknife
from jogging import add_run
from kinematics import QUARTERS, Demo
from kneeling import add_kneeling
from knee_drives import add_knee_drive
from knee_pulls import add_drives
from kneel_rises import add_kneel
from kneeling_weights import add_knee_lift
from lateral_finishes import add_lateral_finish
from lateral_jumps import add_lateral_jump
from leg_paths import add_legs
from loaded_squats import add_loaded_squat
from loop_band import add_loop
from lunge_combinations import add_combination
from lunges import add_lunge
from marching import add_march
from mat_presses import add_mat_press
from mat_reaches import add_mat_reaches
from medicine_ball import add_ball
from mobility import add_tabletop
from paired_lifts import add_lifts
from pikes import add_pike
from plank_hops import add_bear_transition, add_plank_hop
from plank_jacks import add_jack
from pelvic_curls import add_roll
from plank_kicks import add_plank_kick
from plank_turns import add_plank_turn
from planks import add_plank
from press_jacks import add_press_jack
from presses import add_press
from pull_ups import add_high_bar
from pullovers import add_pullover
from raised_press import add_raised_press
from reclined import add_reclined
from resistance_tubes import add_tube
from reverse_table import add_reverse_table
from scissor_steps import add_switch
from seated_rises import add_chair_leg, add_seated
from seated_twists import add_twist
from side_lying import add_side_lying
from side_steps import add_side_step
from side_support import add_side
from skipping import add_skip
from slams import add_bodyweight_slam
from slant_board import add_board
from split_jumps import add_exchange
from ropes import add_rope_drill, add_slam, add_sweep, add_waves
from rolling_situps import add_situp
from skating import add_skate
from skating_steps import add_skating_step
from split_stance import add_elevated, add_split
from squats import add_squat
from squat_kicks import add_squat_kick
from squat_turns import add_twisting_squat
from step_ups import add_platform
from stepping_squats import add_step_squat
from supported_tucks import add_supported
from swings import add_swing
from two_foot_jumps import add_two_foot_jump
from turning_drives import add_turn
from staggered_rows import add_staggered_row
from standing_core import add_crunch
from standing_hinges import add_standing_hinge
from standing_reaches import add_reach
from standing_targets import add_lift
from strap_pilates import add_strap_pilates
from suspended_lunges import add_rear
from suspended_planks import add_toe
from suspension import add_suspension
from vertical import add_vertical
from walking_hops import add_walk_hop
from walking_lunges import add_walking_lunge
from walkout_combinations import add_walkout
from wall_support import add_slide, add_wall
from weighted_bridges import add_weighted_bridge
from wide_stance import add_wide


def add_variant(library: dict, *, id: str, family: str, seconds: float, yaw: float, cues: list[str],
                stops: tuple[float, ...] = QUARTERS, **path: str | bool | float | list[str]) -> None:
    if not isinstance(id, str) or not re.fullmatch(r"[a-z0-9]+(?:-[a-z0-9]+)*", id):
        raise ValueError(f"Invalid exercise ID: {id}")
    if type(seconds) not in (int, float) or not 0.25 <= seconds <= 25:
        raise ValueError("Use 0.25 to 25 seconds per cycle at 144 samples per second")
    if type(yaw) not in (int, float) or not -360 <= yaw <= 360:
        raise ValueError("Use a camera yaw between -360 and 360 degrees")
    if not isinstance(cues, list) or len(cues) != 4 or not all(isinstance(c, str) and c.strip() for c in cues):
        raise ValueError("Supply four nonempty coaching cues")
    if not isinstance(stops, (list, tuple)) or len(stops) != 4 or not all(type(t) in (int, float) for t in stops):
        raise ValueError("Supply four numeric cue times")
    if not 0 == stops[0] < stops[1] < stops[2] < stops[3] < 1:
        raise ValueError("Cue times must start at zero and increase within one cycle")
    if "alternating" in path and type(path["alternating"]) is not bool:
        raise ValueError("alternating must be true or false")
    demo = Demo(id, seconds, yaw, cues, stops)
    builders = {"squat": add_squat, "press": add_press, "prone": add_prone, "reclined": add_reclined,
                "plank": add_plank, "plank_hop": add_plank_hop, "plank_jack": add_jack,
                "climber": add_climber, "blast": add_blast, "bear_transition": add_bear_transition,
                "floor_push": add_floor_push, "plank_turn": add_plank_turn, "plank_kick": add_plank_kick,
                "crawl": add_crawl, "bear_kick": add_kick, "burpee": add_burpee,
                "pike": add_pike, "dip": add_dip, "crab": add_crab, "reverse_table": add_reverse_table,
                "hand_bridge": add_hand_bridge, "glute": add_glute, "hip_thrust": add_thrust,
                "weighted_bridge": add_weighted_bridge, "turning_squat": add_twisting_squat, "mat_press": add_mat_press,
                "lifts": add_lifts, "split": add_split, "elevated": add_elevated, "linked_lunge": add_combination,
                "suspension": add_suspension, "assisted": add_assisted, "rope": add_waves,
                "tube": add_tube, "hand_band": add_hand_band,
                "rope_slam": add_slam, "rope_sweep": add_sweep, "rope_drill": add_rope_drill, "vertical": add_vertical,
                "hops": add_hops, "split_jump": add_exchange, "scissor": add_switch,
                "slam": add_bodyweight_slam,
                "knee_drive": add_knee_drive, "lunge": add_lunge, "curtsy": add_curtsy,
                "kneeling": add_kneeling, "side": add_side, "run": add_run, "march": add_march,
                "raised_press": add_raised_press, "platform": add_platform, "box_jump": add_box_jump,
                "seated": add_seated, "chair_leg": add_chair_leg,
                "bell": add_bell_lift, "bell_drill": add_drill, "bell_press": add_bell_press,
                "halo": add_halo, "bell_hinge": add_hinge, "ball": add_ball,
                "ball_plank": add_ball_plank, "ball_burpee": add_ball_burpee,
                "ball_slam": add_ball_slam, "throw": add_throw,
                "extension": add_extension,
                "hollow": add_hollow, "legs": add_legs, "roll": add_roll, "supported": add_supported,
                "balance": add_balance, "jackknife": add_jackknife, "curls": add_curls, "wall": add_wall,
                "slide": add_slide, "arms": add_arms, "braced": add_braced, "knee_lift": add_knee_lift,
                "loop": add_loop, "band_step": add_band_step, "barbell": add_barbell, "racked": add_rack,
                "bar_press": add_bar_press, "cradle": add_heel, "suspended": add_toe, "rear": add_rear,
                "standing_hinge": add_standing_hinge, "fan": add_fan, "standing_core": add_crunch,
                "standing_reach": add_reach, "squat_kick": add_squat_kick, "loaded_squat": add_loaded_squat,
                "pulls": add_drives, "turning": add_turn, "standing_targets": add_lift, "curl_target": add_targeted,
                "tabletop": add_tabletop, "kneel_rise": add_kneel, "get_up": add_get_up, "turkish": add_turkish,
                "diagonal_getup": add_diagonal, "staggered_row": add_staggered_row,
                "pullover": add_pullover, "shoulder": add_shoulder, "sit_up": add_situp, "wide": add_wide,
                "board": add_board, "high_bar": add_high_bar, "skipping": add_skip,
                "side_step": add_side_step, "step_squat": add_step_squat,
                "lateral_finish": add_lateral_finish, "lateral_jump": add_lateral_jump,
                "skate": add_skate, "skating-step": add_skating_step, "two-foot": add_two_foot_jump,
                "grounded_jack": add_grounded_jack, "press_jack": add_press_jack,
                "swing": add_swing, "seated_twist": add_twist,
                "side_lying": add_side_lying, "mat_reach": add_mat_reaches, "walkout": add_walkout,
                "walk_hop": add_walk_hop, "walking_lunge": add_walking_lunge, "carry": add_carry,
                "diagonal_lift": add_diagonal_lift, "chop": add_chop, "dumbbell_support": add_dumbbell_support,
                "dumbbell_snatch": add_snatch, "strap_pilates": add_strap_pilates}
    builders[family](library, demo, **path)


def add_variants(library: dict, source: Path) -> list[str]:
    rows = json.loads(source.read_text())
    if not isinstance(rows, list) or not rows:
        raise ValueError(f"{source} needs a nonempty array of exercises")
    additions: dict = {}
    for index, row in enumerate(rows, start=1):
        if not isinstance(row, dict):
            raise ValueError(f"{source} row {index} must be an exercise object")
        key = row.get("id")
        try:
            if key in library:
                raise ValueError("Duplicate motion ID")
            add_variant(additions, **row)
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError(f"{source} row {index} ({key}): {error}") from error
    library.update(additions)
    return list(additions)
