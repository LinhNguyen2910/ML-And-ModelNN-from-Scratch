import torch

torch.manual_seed(42)
NUM_SAMPLES = 1000
SEQ_LEN = 4
INPUT_SIZE = 1
HIDDEN_SIZE = 16
NUM_CLASSES = 2
BATCH_SIZE = 32
EPOCHS = 100
LR = 0.05
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def sigmoid(z):
    return 1.0 / (1.0 + torch.exp(-z))


def softmax(logits):
    shifted = logits - logits.max(dim=1, keepdim=True).values
    exp_z = torch.exp(shifted)
    return exp_z / exp_z.sum(dim=1, keepdim=True)


class LSTM:
    def __init__(self, input_size, hidden_size, num_classes, device=DEVICE):
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.num_classes = num_classes
        self.device = device

        self.W_xf = torch.randn(input_size, hidden_size, device=device) * 0.1
        self.W_hf = torch.randn(hidden_size, hidden_size, device=device) * 0.1
        self.b_f = torch.ones(hidden_size, device=device)

        self.W_xi = torch.randn(input_size, hidden_size, device=device) * 0.1
        self.W_hi = torch.randn(hidden_size, hidden_size, device=device) * 0.1
        self.b_i = torch.zeros(hidden_size, device=device)

        self.W_xg = torch.randn(input_size, hidden_size, device=device) * 0.1
        self.W_hg = torch.randn(hidden_size, hidden_size, device=device) * 0.1
        self.b_g = torch.zeros(hidden_size, device=device)

        self.W_xo = torch.randn(input_size, hidden_size, device=device) * 0.1
        self.W_ho = torch.randn(hidden_size, hidden_size, device=device) * 0.1
        self.b_o = torch.zeros(hidden_size, device=device)

        self.W_y = torch.randn(hidden_size, num_classes, device=device) * 0.1
        self.b_y = torch.zeros(num_classes, device=device)

        self.param_names = [
            "W_xf", "W_hf", "b_f",
            "W_xi", "W_hi", "b_i",
            "W_xg", "W_hg", "b_g",
            "W_xo", "W_ho", "b_o",
            "W_y", "b_y",
        ]
        self.parameters = [getattr(self, name) for name in self.param_names]
        self.gradients = {}

    def forward(self, x):
        batch_size, seq_len, _ = x.shape
        h_t = torch.zeros(batch_size, self.hidden_size, device=self.device)
        c_t = torch.zeros(batch_size, self.hidden_size, device=self.device)

        self.h_states = [h_t]
        self.c_states = [c_t]
        self.f_list = []
        self.i_list = []
        self.g_list = []
        self.o_list = []
        self.m_list = []

        for t in range(seq_len):
            x_t = x[:, t, :]

            a_f = torch.matmul(x_t, self.W_xf) + torch.matmul(h_t, self.W_hf) + self.b_f
            a_i = torch.matmul(x_t, self.W_xi) + torch.matmul(h_t, self.W_hi) + self.b_i
            a_g = torch.matmul(x_t, self.W_xg) + torch.matmul(h_t, self.W_hg) + self.b_g
            a_o = torch.matmul(x_t, self.W_xo) + torch.matmul(h_t, self.W_ho) + self.b_o

            f_t = sigmoid(a_f)
            i_t = sigmoid(a_i)
            g_t = torch.tanh(a_g)
            o_t = sigmoid(a_o)

            c_t = f_t * c_t + i_t * g_t
            m_t = torch.tanh(c_t)
            h_t = o_t * m_t

            self.h_states.append(h_t)
            self.c_states.append(c_t)
            self.f_list.append(f_t)
            self.i_list.append(i_t)
            self.g_list.append(g_t)
            self.o_list.append(o_t)
            self.m_list.append(m_t)

        logits = torch.matmul(h_t, self.W_y) + self.b_y
        return logits

    def backward(self, x, y_labels, logits):
        batch_size, seq_len, _ = x.shape
        grads = {name: torch.zeros_like(param) for name, param in zip(self.param_names, self.parameters)}

        probs = softmax(logits)
        y_onehot = torch.nn.functional.one_hot(y_labels, num_classes=self.num_classes).to(logits.dtype)

        # Đạo hàm Cross-Entropy + Softmax theo logits
        dL_dlogits = (probs - y_onehot) / batch_size
        h_last = self.h_states[-1]
        grads["W_y"] += torch.matmul(h_last.T, dL_dlogits)
        grads["b_y"] += dL_dlogits.sum(dim=0)

        dL_dh_next = torch.matmul(dL_dlogits, self.W_y.T)
        dL_dc_next = torch.zeros(batch_size, self.hidden_size, device=self.device)

        for t in reversed(range(seq_len)):
            h_t = self.h_states[t + 1]
            h_prev = self.h_states[t]
            c_prev = self.c_states[t]
            x_t = x[:, t, :]

            f_t = self.f_list[t]
            i_t = self.i_list[t]
            g_t = self.g_list[t]
            o_t = self.o_list[t]
            m_t = self.m_list[t]

            dL_dh_t = dL_dh_next

            dL_do_t = dL_dh_t * m_t
            dL_dm_t = dL_dh_t * o_t

            if t < seq_len - 1:
                dL_dc_t = dL_dm_t * (1.0 - m_t ** 2) + dL_dc_next * self.f_list[t + 1]
            else:
                dL_dc_t = dL_dm_t * (1.0 - m_t ** 2)

            dL_df_t = dL_dc_t * c_prev
            dL_di_t = dL_dc_t * g_t
            dL_dg_t = dL_dc_t * i_t
            dL_dc_next = dL_dc_t * f_t

            da_f = dL_df_t * f_t * (1.0 - f_t)
            da_i = dL_di_t * i_t * (1.0 - i_t)
            da_g = dL_dg_t * (1.0 - g_t ** 2)
            da_o = dL_do_t * o_t * (1.0 - o_t)

            dL_dh_next = torch.zeros(batch_size, self.hidden_size, device=self.device)
            for gate, da in [("f", da_f), ("i", da_i), ("g", da_g), ("o", da_o)]:
                grads[f"W_x{gate}"] += torch.matmul(x_t.T, da)
                grads[f"W_h{gate}"] += torch.matmul(h_prev.T, da)
                grads[f"b_{gate}"] += da.sum(dim=0)
                dL_dh_next += torch.matmul(da, getattr(self, f"W_h{gate}").T)

        self.gradients = grads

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

    model = LSTM(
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