import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader

# -----------------------------
# Simple Dataset
# -----------------------------
class QADataset(Dataset):
    def __init__(self, texts, questions, labels, vocab):
        self.texts = texts
        self.questions = questions
        self.labels = labels
        self.vocab = vocab

    def encode(self, text):
        return [self.vocab.get(word, 0) for word in text.split()]

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        combined = self.texts[idx] + " " + self.questions[idx]
        encoded = torch.tensor(self.encode(combined), dtype=torch.long)
        label = torch.tensor(self.labels[idx], dtype=torch.long)
        return encoded, label


# -----------------------------
# LSTM Model
# -----------------------------
class LSTM_QA(nn.Module):
    def __init__(self, vocab_size, embed_dim, hidden_dim, output_dim):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim)
        self.lstm = nn.LSTM(embed_dim, hidden_dim, batch_first=True)
        self.fc = nn.Linear(hidden_dim, output_dim)

    def forward(self, x):
        x = self.embedding(x)
        _, (hidden, _) = self.lstm(x)
        output = self.fc(hidden[-1])
        return output


# -----------------------------
# Dummy Training Example
# -----------------------------
if __name__ == "__main__":

    texts = [
        "the exam fee refund policy states students can apply within thirty days"
    ]

    questions = [
        "what is the refund period"
    ]

    labels = [0]  # dummy label

    vocab = {}
    idx = 1
    for sentence in texts + questions:
        for word in sentence.split():
            if word not in vocab:
                vocab[word] = idx
                idx += 1

    dataset = QADataset(texts, questions, labels, vocab)
    loader = DataLoader(dataset, batch_size=1, shuffle=True)

    model = LSTM_QA(
        vocab_size=len(vocab) + 1,
        embed_dim=50,
        hidden_dim=64,
        output_dim=2
    )

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)

    for epoch in range(3):
        for x, y in loader:
            optimizer.zero_grad()
            output = model(x)
            loss = criterion(output, y)
            loss.backward()
            optimizer.step()

        print(f"Epoch {epoch+1}, Loss: {loss.item():.4f}")
