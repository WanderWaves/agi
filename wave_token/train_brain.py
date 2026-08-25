import math
import random

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader


# ============================================================
# TOKEN VOCABULARY
# ============================================================

VOCAB = {
    "INTENSITY_HIGH": 0,
    "INTENSITY_LOW": 1,

    "PHASE_POSITIVE": 2,
    "PHASE_NEGATIVE": 3,
    "PHASE_NEUTRAL": 4,

    "GRADIENT_RIGHT": 5,
    "GRADIENT_LEFT": 6,
    "GRADIENT_X_NEUTRAL": 7,

    "GRADIENT_UP": 8,
    "GRADIENT_DOWN": 9,
    "GRADIENT_Y_NEUTRAL": 10,

    "PAD": 11,
}


ACTIONS = {
    "LEFT": 0,
    "RIGHT": 1,
    "UP": 2,
    "DOWN": 3,
    "STAY": 4,
}


# ============================================================
# TEACHER POLICY
# ============================================================

def teacher_action(observation):

    gx = observation["gradient_x"]
    gy = observation["gradient_y"]

    if abs(gx) > abs(gy):

        if gx > 0.01:
            return ACTIONS["RIGHT"]

        if gx < -0.01:
            return ACTIONS["LEFT"]

    else:

        if gy > 0.01:
            return ACTIONS["UP"]

        if gy < -0.01:
            return ACTIONS["DOWN"]

    return ACTIONS["STAY"]


# ============================================================
# TOKENIZER
# ============================================================

def observation_to_tokens(obs):

    tokens = []

    if obs["intensity"] > 1.0:
        tokens.append("INTENSITY_HIGH")
    else:
        tokens.append("INTENSITY_LOW")

    if obs["phase"] > 0.5:
        tokens.append("PHASE_POSITIVE")
    elif obs["phase"] < -0.5:
        tokens.append("PHASE_NEGATIVE")
    else:
        tokens.append("PHASE_NEUTRAL")

    if obs["gradient_x"] > 0.01:
        tokens.append("GRADIENT_RIGHT")
    elif obs["gradient_x"] < -0.01:
        tokens.append("GRADIENT_LEFT")
    else:
        tokens.append("GRADIENT_X_NEUTRAL")

    if obs["gradient_y"] > 0.01:
        tokens.append("GRADIENT_UP")
    elif obs["gradient_y"] < -0.01:
        tokens.append("GRADIENT_DOWN")
    else:
        tokens.append("GRADIENT_Y_NEUTRAL")

    return tokens


# ============================================================
# SYNTHETIC EXPERIENCE DATASET
# ============================================================

class WaveDataset(Dataset):

    def __init__(self, size=10000):

        self.samples = []

        for _ in range(size):

            observation = {
                "intensity": random.uniform(
                    0.0,
                    3.0
                ),

                "phase": random.uniform(
                    -math.pi,
                    math.pi
                ),

                "gradient_x": random.uniform(
                    -1.0,
                    1.0
                ),

                "gradient_y": random.uniform(
                    -1.0,
                    1.0
                ),
            }

            tokens = observation_to_tokens(
                observation
            )

            token_ids = [
                VOCAB[token]
                for token in tokens
            ]

            action = teacher_action(
                observation
            )

            self.samples.append(
                (
                    token_ids,
                    action
                )
            )

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):

        tokens, action = self.samples[index]

        return (
            torch.tensor(
                tokens,
                dtype=torch.long
            ),
            torch.tensor(
                action,
                dtype=torch.long
            )
        )


# ============================================================
# TINY TRANSFORMER
# ============================================================

class TinyBrain(nn.Module):

    def __init__(
        self,
        vocab_size,
        embedding_dim=32,
        heads=4,
        layers=2,
        actions=5,
    ):

        super().__init__()

        self.embedding = nn.Embedding(
            vocab_size,
            embedding_dim
        )

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embedding_dim,
            nhead=heads,
            dim_feedforward=64,
            batch_first=True,
        )

        self.transformer = nn.TransformerEncoder(
            encoder_layer,
            num_layers=layers
        )

        self.output = nn.Linear(
            embedding_dim,
            actions
        )

    def forward(self, tokens):

        x = self.embedding(tokens)

        x = self.transformer(x)

        # Mean pooling.
        x = x.mean(dim=1)

        return self.output(x)


# ============================================================
# TRAIN
# ============================================================

def main():

    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    print("Device:", device)

    dataset = WaveDataset(
        size=10000
    )

    loader = DataLoader(
        dataset,
        batch_size=64,
        shuffle=True
    )

    model = TinyBrain(
        vocab_size=len(VOCAB)
    ).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=0.001
    )

    loss_function = nn.CrossEntropyLoss()

    epochs = 15

    for epoch in range(epochs):

        total_loss = 0.0
        correct = 0
        total = 0

        for tokens, actions in loader:

            tokens = tokens.to(device)
            actions = actions.to(device)

            optimizer.zero_grad()

            predictions = model(
                tokens
            )

            loss = loss_function(
                predictions,
                actions
            )

            loss.backward()

            optimizer.step()

            total_loss += loss.item()

            predicted_actions = predictions.argmax(
                dim=1
            )

            correct += (
                predicted_actions == actions
            ).sum().item()

            total += actions.size(0)

        accuracy = correct / total

        print(
            f"Epoch {epoch + 1:02d} | "
            f"Loss {total_loss / len(loader):.4f} | "
            f"Accuracy {accuracy * 100:.2f}%"
        )

    torch.save(
        model.state_dict(),
        "tiny_brain.pt"
    )

    print()
    print("Saved: tiny_brain.pt")


if __name__ == "__main__":
    main()