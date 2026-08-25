import math
import numpy as np
import matplotlib.pyplot as plt


# ============================================================
# ACTION TOKENS
# ============================================================

ACTIONS = {
    "LEFT":  (-1, 0),
    "RIGHT": (1, 0),
    "UP":    (0, 1),
    "DOWN":  (0, -1),
    "STAY":  (0, 0),
}


# ============================================================
# PARTICLE
# ============================================================

class WaveParticle:

    def __init__(
        self,
        name,
        x,
        y,
        amplitude=1.0,
        phase=0.0,
        frequency=0.5,
        speed=0.35,
    ):
        self.name = name

        self.x = float(x)
        self.y = float(y)

        self.amplitude = amplitude
        self.phase = phase
        self.frequency = frequency
        self.speed = speed

        self.observation = {
            "intensity": 0.0,
            "phase": 0.0,
            "gradient_x": 0.0,
            "gradient_y": 0.0,
        }

        self.action = "STAY"

        # Short-term memory.
        self.memory = []

    # --------------------------------------------------------
    # PERCEPTION
    # --------------------------------------------------------

    def observe(self, field):

        x = int(round(self.x))
        y = int(round(self.y))

        height, width = field.shape

        x = np.clip(x, 1, width - 2)
        y = np.clip(y, 1, height - 2)

        local = field[y, x]

        intensity = abs(local) ** 2
        phase = np.angle(local)

        gradient_x = (
            abs(field[y, x + 1]) ** 2
            - abs(field[y, x - 1]) ** 2
        )

        gradient_y = (
            abs(field[y + 1, x]) ** 2
            - abs(field[y - 1, x]) ** 2
        )

        self.observation = {
            "intensity": float(intensity),
            "phase": float(phase),
            "gradient_x": float(gradient_x),
            "gradient_y": float(gradient_y),
        }

    # --------------------------------------------------------
    # TOKENIZATION
    # --------------------------------------------------------

    def observation_tokens(self):

        obs = self.observation

        tokens = []

        # Intensity token
        if obs["intensity"] > 1.0:
            tokens.append("INTENSITY_HIGH")
        else:
            tokens.append("INTENSITY_LOW")

        # Phase token
        if obs["phase"] > 0.5:
            tokens.append("PHASE_POSITIVE")
        elif obs["phase"] < -0.5:
            tokens.append("PHASE_NEGATIVE")
        else:
            tokens.append("PHASE_NEUTRAL")

        # X direction
        if obs["gradient_x"] > 0.01:
            tokens.append("GRADIENT_RIGHT")
        elif obs["gradient_x"] < -0.01:
            tokens.append("GRADIENT_LEFT")
        else:
            tokens.append("GRADIENT_X_NEUTRAL")

        # Y direction
        if obs["gradient_y"] > 0.01:
            tokens.append("GRADIENT_UP")
        elif obs["gradient_y"] < -0.01:
            tokens.append("GRADIENT_DOWN")
        else:
            tokens.append("GRADIENT_Y_NEUTRAL")

        return tokens

    # --------------------------------------------------------
    # DECISION
    # --------------------------------------------------------

    def decide(self):

        gx = self.observation["gradient_x"]
        gy = self.observation["gradient_y"]

        # Find strongest direction.
        if abs(gx) > abs(gy):

            if gx > 0.01:
                action = "RIGHT"

            elif gx < -0.01:
                action = "LEFT"

            else:
                action = "STAY"

        else:

            if gy > 0.01:
                action = "UP"

            elif gy < -0.01:
                action = "DOWN"

            else:
                action = "STAY"

        self.action = action

        return action

    # --------------------------------------------------------
    # ACTION
    # --------------------------------------------------------

    def act(self, width, height):

        dx, dy = ACTIONS[self.action]

        old_x = self.x
        old_y = self.y

        self.x += dx * self.speed
        self.y += dy * self.speed

        self.x = np.clip(
            self.x,
            2,
            width - 3
        )

        self.y = np.clip(
            self.y,
            2,
            height - 3
        )

        # Record experience.
        experience = {
            "observation": self.observation.copy(),
            "tokens": self.observation_tokens(),
            "action": self.action,
            "position_before": (old_x, old_y),
            "position_after": (self.x, self.y),
        }

        self.memory.append(experience)

        # Keep only recent memory.
        if len(self.memory) > 1000:
            self.memory.pop(0)


# ============================================================
# WORLD
# ============================================================

class WaveWorld:

    def __init__(
        self,
        width=120,
        height=70
    ):

        self.width = width
        self.height = height

        self.x, self.y = np.meshgrid(
            np.arange(width),
            np.arange(height)
        )

        self.particles = []

    def add_particle(self, particle):

        self.particles.append(particle)

    # --------------------------------------------------------
    # WAVE FIELD
    # --------------------------------------------------------

    def calculate_field(self, t):

        field = np.zeros(
            (self.height, self.width),
            dtype=np.complex128
        )

        for particle in self.particles:

            distance = np.sqrt(
                (self.x - particle.x) ** 2
                +
                (self.y - particle.y) ** 2
            )

            distance = np.maximum(
                distance,
                0.5
            )

            phase = (
                particle.frequency * distance
                - t
                + particle.phase
            )

            wave = (
                particle.amplitude
                *
                np.exp(1j * phase)
                /
                np.sqrt(distance)
            )

            field += wave

        return field

    # --------------------------------------------------------
    # PERCEPTION
    # --------------------------------------------------------

    def perceive(self, field):

        for particle in self.particles:

            particle.observe(field)

    # --------------------------------------------------------
    # DECISION
    # --------------------------------------------------------

    def decide(self):

        for particle in self.particles:

            particle.decide()

    # --------------------------------------------------------
    # ACTION
    # --------------------------------------------------------

    def act(self):

        for particle in self.particles:

            particle.act(
                self.width,
                self.height
            )


# ============================================================
# MAIN
# ============================================================

def main():

    world = WaveWorld(
        width=120,
        height=70
    )

    world.add_particle(
        WaveParticle(
            name="A",
            x=35,
            y=35,
            phase=0.0,
            speed=0.35,
        )
    )

    world.add_particle(
        WaveParticle(
            name="B",
            x=85,
            y=35,
            phase=math.pi,
            speed=0.35,
        )
    )

    plt.ion()

    fig, (ax_wave, ax_info) = plt.subplots(
        1,
        2,
        figsize=(14, 7)
    )

    t = 0.0

    while plt.fignum_exists(fig.number):

        # ====================================================
        # 1. WORLD
        # ====================================================

        field = world.calculate_field(t)

        # ====================================================
        # 2. PERCEPTION
        # ====================================================

        world.perceive(field)

        # ====================================================
        # 3. TOKENIZATION + DECISION
        # ====================================================

        world.decide()

        # ====================================================
        # 4. ACTION
        # ====================================================

        world.act()

        intensity = abs(field) ** 2

        # ====================================================
        # VISUALIZATION
        # ====================================================

        ax_wave.clear()

        ax_wave.imshow(
            intensity,
            origin="lower",
            vmin=0,
            vmax=0.35,
            interpolation="bilinear"
        )

        for particle in world.particles:

            ax_wave.scatter(
                particle.x,
                particle.y,
                s=130,
                marker="o"
            )

            ax_wave.text(
                particle.x + 2,
                particle.y + 2,
                particle.name,
                fontsize=12
            )

        ax_wave.set_title(
            "WAVE FIELD"
        )

        ax_wave.set_xticks([])
        ax_wave.set_yticks([])

        # ====================================================
        # INTERNAL COGNITION
        # ====================================================

        ax_info.clear()

        lines = []

        for particle in world.particles:

            obs = particle.observation

            tokens = particle.observation_tokens()

            lines.append(
                f"{particle.name}\n"
                f"  position : "
                f"({particle.x:6.2f}, {particle.y:6.2f})\n"
                f"  intensity: "
                f"{obs['intensity']:8.4f}\n"
                f"  phase    : "
                f"{obs['phase']:8.4f}\n"
                f"  grad X   : "
                f"{obs['gradient_x']:8.4f}\n"
                f"  grad Y   : "
                f"{obs['gradient_y']:8.4f}\n"
                f"  tokens   : "
                f"{tokens}\n"
                f"  ACTION   : "
                f"{particle.action}\n"
                f"  memory   : "
                f"{len(particle.memory)}\n"
            )

        ax_info.text(
            0.03,
            0.97,
            "\n".join(lines),
            transform=ax_info.transAxes,
            verticalalignment="top",
            fontsize=9,
            family="monospace"
        )

        ax_info.set_title(
            "PERCEPTION → TOKENS → ACTION → MEMORY"
        )

        ax_info.axis("off")

        fig.suptitle(
            f"TINY-WAVE v0.7    t={t:.2f}"
        )

        plt.tight_layout()
        plt.pause(0.03)

        t += 0.08

    plt.ioff()


if __name__ == "__main__":
    main()