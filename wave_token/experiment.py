import math

from tokens import Token, compose


def show_interaction(a, b):
    result, strength = compose(a, b)

    print()
    print(f"{a.name} + {b.name}")
    print("-" * 40)
    print(f"Interaction strength : {strength:+.3f}")
    print(f"Result               : {result.name}")
    print(f"Amplitude            : {result.wave.amplitude.item():.3f}")
    print(f"Phase                : {result.wave.phase.item():.3f}")
    print(f"Probability          : {result.wave.probability().item():.3f}")

    return result


def main():
    print("=== TINY-WAVE v0.3 ===")
    print("PHASE + PARTICLE INTERACTION")
    print()

    red = Token(
        "RED",
        amplitude=1.0,
        phase=0.0
    )

    ball = Token(
        "BALL",
        amplitude=1.0,
        phase=math.pi / 2
    )

    moving = Token(
        "MOVING",
        amplitude=1.0,
        phase=math.pi
    )

    wall = Token(
        "WALL",
        amplitude=1.0,
        phase=3 * math.pi / 2
    )

    print("Primitive particles:")
    print(red)
    print(ball)
    print(moving)
    print(wall)

    red_ball = show_interaction(
        red,
        ball
    )

    red_ball_moving = show_interaction(
        red_ball,
        moving
    )

    show_interaction(
        red_ball_moving,
        wall
    )


if __name__ == "__main__":
    main()