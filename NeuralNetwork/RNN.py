import torch

torch.manual_seed(42)
NUM_SAMPLES = 1000
SEQ_LEN = 4
INPUT_SIZE = 1
HIDDEN_SIZE = 16
NUM_CLASSES = 2
BATCH_SIZE = 32
EPOCHS = 30
LR = 0.02
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def softmax(logits):
    shifted = logits - logits.max(dim=1, keepdim=True).values
    exp_z = torch.exp(shifted)
    return exp_z / exp_z.sum(dim=1, keepdim=True)


class RNN:
    def __init__(self, input_size, hidden_size, num_classes, device=DEVICE):
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.num_classes = num_classes
        self.device = device

        self.W_x = torch.randn(input_size, hidden_size, device=device) * 0.1
        self.W_s = torch.randn(hidden_size, hidden_size, device=device) * 0.1
        self.W_y = torch.randn(hidden_size, num_classes, device=device) * 0.1
        self.b_s = torch.zeros(hidden_size, device=device)
        self.b_y = torch.zeros(num_classes, device=device)

        self.param_names = ["W_x", "W_s", "b_s", "W_y", "b_y"]
        self.parameters = [self.W_x, self.W_s, self.b_s, self.W_y, self.b_y]
        self.gradients = {}

    def forward(self, x):
        batch_size, seq_len, _ = x.shape
        S_t = torch.zeros(batch_size, self.hidden_size, device=self.device)
        self.S_states = [S_t]

        for t in range(seq_len):
            x_t = x[:, t, :]
            z_t = torch.matmul(x_t, self.W_x) + torch.matmul(S_t, self.W_s) + self.b_s
            S_t = torch.tanh(z_t)
            self.S_states.append(S_t)

        logits = torch.matmul(S_t, self.W_y) + self.b_y
        return logits

    def backward(self, x, y_labels, logits):
        batch_size, seq_len, _ = x.shape

        dW_x = torch.zeros_like(self.W_x)
        dW_s = torch.zeros_like(self.W_s)
        db_s = torch.zeros_like(self.b_s)
        dW_y = torch.zeros_like(self.W_y)
        db_y = torch.zeros_like(self.b_y)

        probs = softmax(logits)
        y_onehot = torch.nn.functional.one_hot(y_labels, num_classes=self.num_classes).to(logits.dtype)
        dL_dlogits = (probs - y_onehot) / batch_size

        S_last = self.S_states[-1]
        dW_y += torch.matmul(S_last.T, dL_dlogits)
        db_y += dL_dlogits.sum(dim=0)

        dL_dS_next = torch.matmul(dL_dlogits, self.W_y.T)

        for t in reversed(range(seq_len)):
            S_t = self.S_states[t + 1]
            S_prev = self.S_states[t]
            x_t = x[:, t, :]

            dL_dS_t = dL_dS_next
            dL_dz_t = dL_dS_t * (1.0 - S_t ** 2)
            dW_x += torch.matmul(x_t.T, dL_dz_t)
            dW_s += torch.matmul(S_prev.T, dL_dz_t)
            db_s += dL_dz_t.sum(dim=0)
            dL_dS_next = torch.matmul(dL_dz_t, self.W_s.T)

        self.gradients = {"W_x": dW_x, "W_s": dW_s, "b_s": db_s, "W_y": dW_y, "b_y": db_y}

    def zero_grad(self):
        self.gradients = {
            name: torch.zeros_like(param)
            for name, param in zip(self.param_names, self.parameters)
        }

    def update(self, lr):
        with torch.no_grad():
            for name, param in zip(self.param_names, self.parameters):
                param -= lr * self.gradients[name]


def cross_entropy_loss(logits, y_labels):
    probs = softmax(logits).clamp(min=1e-12)
    y_onehot = torch.nn.functional.one_hot(y_labels, num_classes=logits.size(1)).to(logits.dtype)
    return -(y_onehot * torch.log(probs)).sum(dim=1).mean()


def main():
    X = torch.randn(NUM_SAMPLES, SEQ_LEN, INPUT_SIZE, device=DEVICE)
    y = (X.sum(dim=(1, 2)) > 0).long()

    X_train, X_test = X[:800], X[800:]
    y_train, y_test = y[:800], y[800:]

    model = RNN(
        input_size=INPUT_SIZE,
        hidden_size=HIDDEN_SIZE,
        num_classes=NUM_CLASSES,
        device=DEVICE,
    )

    for epoch in range(EPOCHS):
        indices = torch.randperm(X_train.size(0), device=DEVICE)
        total_loss = 0.0

        for start in range(0, X_train.size(0), BATCH_SIZE):
            batch_indices = indices[start:start + BATCH_SIZE]
            x_batch = X_train[batch_indices]
            y_batch = y_train[batch_indices]

            model.zero_grad()
            logits = model.forward(x_batch)
            loss = cross_entropy_loss(logits, y_batch)
            model.backward(x_batch, y_batch, logits)
            model.update(LR)
            total_loss += loss.item() * x_batch.size(0)

        average_loss = total_loss / X_train.size(0)
        if (epoch + 1) % 5 == 0:
            print(f"Epoch [{epoch + 1}/{EPOCHS}], Loss: {average_loss:.4f}")

    with torch.no_grad():
        test_logits = model.forward(X_test)
        test_loss = cross_entropy_loss(test_logits, y_test)
        preds = test_logits.argmax(dim=1)
        acc = (preds == y_test).float().mean().item() * 100.0
        print(f"\nTest CE Loss: {test_loss.item():.6f} | Accuracy: {acc:.2f}%")
        print("Dự đoán lớp:", preds[:10].tolist())
        print("Nhãn thật:   ", y_test[:10].tolist())

if __name__ == "__main__":
    main()