"""
ASL fingerspelling teacher / identifier.

Run: python main.py
Quit: Q or Esc
"""

from __future__ import annotations

import cv2

import config
from asl import ASL_LETTERS, detect_asl, letter_char, letter_description
from combo import ComboMatcher
from effects import FireballEffect, ShadowCloneEffect
from hands import HandTracker, draw_landmarks
from naruto import ShadowCloneDetector, detect_naruto
from teacher import PracticeCoach, WordSpeller


def draw_hud(
    frame,
    *,
    raw_letter: str | None,
    pending_letter: str | None,
    current_word: str,
    last_word: str,
    practice_char: str | None,
    practice_hint: str | None,
    easter_egg: str | None,
    hand_count: int,
) -> None:
    h, w = frame.shape[:2]

    cv2.rectangle(frame, (10, 10), (480, 180), (20, 20, 20), -1)
    cv2.putText(frame, "ASL Finger Spelling", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
    hand_color = (0, 255, 128) if hand_count >= 2 else (0, 180, 255) if hand_count == 1 else (120, 120, 120)
    cv2.putText(
        frame,
        f"Hands: {hand_count}/{config.MAX_NUM_HANDS}",
        (340, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        hand_color,
        2,
    )
    cv2.putText(
        frame,
        f"Detected: {letter_char(raw_letter)}",
        (20, 75),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (180, 180, 180),
        1,
    )
    cv2.putText(
        frame,
        f"Locked: {pending_letter or '—'}",
        (20, 105),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 255, 128),
        2,
    )

    if raw_letter:
        cv2.putText(
            frame,
            letter_description(raw_letter)[:44],
            (20, 135),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (160, 160, 160),
            1,
        )

    spelling = current_word or "(sign letters to spell)"
    cv2.putText(frame, f"Spelling: {spelling}", (20, h - 80), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    if last_word:
        cv2.putText(frame, f"Last word: {last_word}", (20, h - 50), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 220, 255), 1)

    if practice_char:
        cv2.rectangle(frame, (w - 320, 10), (w - 10, 110), (30, 30, 60), -1)
        cv2.putText(frame, "Practice", (w - 300, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 255), 1)
        cv2.putText(frame, f"Sign: {practice_char}", (w - 300, 75), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
        if practice_hint:
            cv2.putText(
                frame,
                practice_hint[:38],
                (w - 300, 100),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.4,
                (160, 160, 200),
                1,
            )

    chars = [ASL_LETTERS[k].char for k in sorted(ASL_LETTERS.keys(), key=lambda k: ASL_LETTERS[k].char)]
    alpha_line = " ".join(chars)
    cv2.putText(frame, f"Letters: {alpha_line}", (20, h - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (180, 180, 180), 1)

    if easter_egg:
        cv2.putText(frame, easter_egg, (w // 2 - 140, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 200, 255), 2)


def main() -> None:
    cap = cv2.VideoCapture(config.CAMERA_INDEX)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, config.FRAME_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, config.FRAME_HEIGHT)

    if not cap.isOpened():
        raise RuntimeError("Could not open webcam. Check CAMERA_INDEX in config.py.")

    tracker = HandTracker()
    speller = WordSpeller()
    coach = PracticeCoach()
    fireball_matcher = ComboMatcher()
    shadow_clone_detector = ShadowCloneDetector()
    fireball = FireballEffect()
    shadow_clone = ShadowCloneEffect()
    easter_egg_msg: str | None = None

    print("ASL Finger Spelling Teacher")
    print("Implemented letters:", ", ".join(sorted(ASL_LETTERS[k].char for k in ASL_LETTERS)))
    print("Press Q or Esc to quit.")

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            frame = cv2.flip(frame, 1)
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            hand_sets = tracker.process(rgb)

            raw_asl: str | None = None
            raw_naruto: str | None = None
            for i, hand in enumerate(hand_sets):
                draw_landmarks(frame, hand, color_index=i)
            if hand_sets:
                raw_asl = detect_asl(hand_sets[0].landmarks)
                raw_naruto = detect_naruto(hand_sets[0].landmarks)

            speller_result = speller.update(raw_asl)
            if speller_result.completed_word:
                print(f"[WORD] {speller_result.completed_word}")
            if speller_result.locked_letter_id and coach.check(speller_result.locked_letter_id):
                print(f"[PRACTICE] Nice! Next letter: {coach.target_char}")

            fireball_event = fireball_matcher.update(raw_naruto)
            if fireball_event:
                easter_egg_msg = f"JUTSU: {fireball_event.combo_name}!"
                fireball.trigger(fireball_event.combo_name)
                print(f"[EASTER EGG] {fireball_event.combo_name}: {' -> '.join(fireball_event.signs)}")

            landmarks = [hand.landmarks for hand in hand_sets]
            if shadow_clone_detector.update(landmarks if landmarks else None):
                easter_egg_msg = "JUTSU: Shadow Clone!"
                shadow_clone.trigger()
                print("[EASTER EGG] Shadow Clone")

            if shadow_clone.active:
                frame = shadow_clone.render(frame)
            elif fireball.active:
                frame = fireball.render(frame)

            effect_active = fireball.active or shadow_clone.active
            draw_hud(
                frame,
                raw_letter=raw_asl,
                pending_letter=speller.pending_letter,
                current_word=speller.current_word,
                last_word=speller.last_word,
                practice_char=coach.target_char,
                practice_hint=coach.target_description,
                easter_egg=easter_egg_msg if effect_active else None,
                hand_count=len(hand_sets),
            )

            cv2.imshow("ASL Teacher", frame)
            key = cv2.waitKey(1) & 0xFF
            if key in (27, ord("q")):
                break
    finally:
        tracker.close()
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
