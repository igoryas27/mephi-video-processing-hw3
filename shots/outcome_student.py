"""Часть 1: реализуйте функции для мяча, бросков и обучения модели.

Начните с track_ball и find_candidates, затем перейдите к обучению.
Загрузка данных, сохранение весов, оценка и видео уже готовы.
"""

import copy
import numpy as np
import torch
from torch import nn


class FrameBaseline(nn.Module):
    """Готовый пример: модель исхода по последнему кадру окна."""

    def __init__(self):
        """Создать небольшую сеть: 70 признаков → 32 числа → один logit."""
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(70, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
        )

    def forward(self, features):
        """Преобразовать тензор [пачка, время, 70] в logits [пачка]."""
        last_frame = features[:, -1]
        return self.net(last_frame).squeeze(-1)


class TemporalOutcomeModel(nn.Module):
    """Модель исхода броска: последний кадр, среднее или GRU."""

    def __init__(self, kind="gru"):
        """Создать слои выбранной модели.

        Аргументы:
            kind (str): «last», «mean» или «gru». Для «last» можно
                использовать готовый FrameBaseline.
        """
        super().__init__()
        if kind not in ("last", "mean", "gru"):
            raise ValueError(f"Unknown model: {kind}")
        self.kind = kind
        self.projection = nn.Sequential(nn.Linear(70, 32), nn.ReLU())
        if kind == "gru":
            self.gru = nn.GRU(32, 32, batch_first=True)
        self.head = nn.Linear(32, 1)

    def forward(self, features):
        """Вычислить исход для каждого окна.

        Аргументы:
            features (torch.Tensor): окна [пачка, время, 70].

        Возвращает:
            torch.Tensor: logits [пачка], без sigmoid.
        """

        if self.kind == "last":
            h = self.projection(features[:, -1])

        elif self.kind == "mean":
            h = self.projection(features.mean(dim=1))

        else:
            _, hidden = self.gru(self.projection(features))
            h = hidden[-1]

        return self.head(h).squeeze(-1)


def build_training_windows(features, time_s, attempts, length):
    """Собрать окна с известными исходами для обучения.

    Аргументы:
        features (np.ndarray): признаки [кадры, признаки], уже нормализованы.
        time_s (np.ndarray): время каждого шага в секундах.
        attempts (list[dict]): попытки с reference_time_s и outcome.
        length (int): число шагов в окне.

    Возвращает:
        tuple: X [окна, length, признаки] и y [окна], оба float32.
            made = 1, missed = 0; uncertain пропускается.

    Концы окон: range(length - 1, len(features), 2). Конец должен попасть
    в интервал [reference_time_s + 0.8, reference_time_s + 1.8].
    Если примеров нет, верните пустые массивы с теми же размерностями.
    """
    if length <= 0:
        raise ValueError("length must be positive")
    
    x, t = np.asarray(features), np.asarray(time_s)
    known = [(a["reference_time_s"], float(a["outcome"] == "made"))
             for a in attempts if a["outcome"] in ("made", "missed")]
    
    windows, labels = [], []

    for end in range(length - 1, len(x), 2):
        for ref, label in known:

            if ref + 0.8 - 1e-9 <= t[end] <= ref + 1.8 + 1e-9:
                windows.append(x[end-length+1:end+1])
                labels.append(label)
                break
    return (np.asarray(windows, dtype=np.float32).reshape(-1, length, x.shape[1]),
            np.asarray(labels, dtype=np.float32))


def train_model(model, train_data, validation_data, config):
    """Обучить переданную модель на CPU и восстановить её лучшие веса.

    Аргументы:
        model (nn.Module): модель, которую нужно обучить.
        train_data (tuple): обучающие массивы (X, y).
        validation_data (tuple): проверочные массивы (X, y).
        config (dict): epochs — число эпох, lr — шаг обучения, seed.

    Возвращает:
        dict: curve — список {epoch, train_loss, validation_brier};
            best_epoch — номер лучшей эпохи, начиная с 1.

    Используйте BCEWithLogitsLoss. Лучшие веса выбирайте по минимальному
    validation Brier. Сохранять файлы здесь не нужно: это делает runner.
    """
    torch.manual_seed(config.get("seed", 17))

    generator = torch.Generator().manual_seed(config.get("seed", 17))
    tx, ty = (torch.as_tensor(a, dtype=torch.float32) for a in train_data)
    vx, vy = (torch.as_tensor(a, dtype=torch.float32) for a in validation_data)

    if not len(tx) or not len(vx):
        raise ValueError("Empty training or validation set")
    
    model.cpu()
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.get("lr", 0.001))
    criterion = nn.BCEWithLogitsLoss()
    curve, best_epoch, best_brier, best_weights = [], 0, float("inf"), None
    batch_size = config.get("batch_size", 64)
    patience = config.get("patience", 20)

    for epoch in range(1, config.get("epochs", 120) + 1):
        model.train()
        loss_total = 0.0
        indices = torch.randperm(len(tx), generator=generator)

        for start in range(0, len(tx), batch_size):
            ix = indices[start:start+batch_size]
            optimizer.zero_grad()
            loss = criterion(model(tx[ix]), ty[ix])
            loss.backward()
            optimizer.step()
            loss_total += loss.item() * len(ix)

        model.eval()
        with torch.no_grad():
            brier = (model(vx).sigmoid() - vy).square().mean().item()
        curve.append(dict(epoch=epoch, train_loss=loss_total / len(tx),
                          validation_brier=brier))
        if brier < best_brier:
            
            best_brier, best_epoch = brier, epoch
            best_weights = copy.deepcopy(model.state_dict())
        if epoch - best_epoch >= patience:
            break
    model.load_state_dict(best_weights)
    return dict(curve=curve, best_epoch=best_epoch)


def track_ball(detections, rim):
    """Сопроводить мяч фильтром Калмана, используя только доступное прошлое.

    Аргументы:
        detections (list): шаги (frame, time_s, объекты). Каждый объект —
            словарь с class_name, confidence и box = [x1, y1, x2, y2].
        rim (np.ndarray): прямоугольник кольца [x1, y1, x2, y2].

    Возвращает:
        list[dict]: по одному состоянию на шаг: frame, time_s, observed,
            x, y, vx, vy. Координаты — в пикселях, скорости — в пикселях/с.
            До появления состояния x, y, vx, vy равны None.

    Обработайте пропуски и выбросы. При прогнозе без принятого наблюдения
    observed = False. Входные данные не изменяйте.
    """
    w = float(rim[2] - rim[0])
    sigma_z = max(3.0, 0.08 * w)
    sigma_a = 25 * w
    H = np.eye(4)[:2]
    R = np.eye(2) * sigma_z**2
    state, P, last_t, last_observed = None, None, None, None
    rows = []
    for frame, time_s, objects in detections:
        t = float(time_s)
        candidates = [(np.asarray(d["box"], float).reshape(2, 2).mean(axis=0),
                       float(d["confidence"]))
                      for d in objects if d["class_name"] == "ball"]
        observed = False
        if state is not None:
            dt = t - last_t
            F = np.eye(4)
            F[:2, 2:] = dt * np.eye(2)
            G = np.vstack((0.5 * dt**2 * np.eye(2), dt * np.eye(2)))
            state = F @ state
            P = F @ P @ F.T + sigma_a**2 * (G @ G.T)
        # После длительного исчезновения старая траектория ненадёжна.
        if state is None or t - last_observed > 0.7:
            if candidates:
                z, _ = max(candidates, key=lambda pair: pair[1])
                state = np.r_[z, 0., 0.]
                P = np.diag([sigma_z**2]*2 + [(20*w)**2]*2)
                observed = True
        elif candidates:
            S = H @ P @ H.T + R
            invS = np.linalg.inv(S)
            innovations = [z - H @ state for z, _ in candidates]
            scores = [float(v @ invS @ v) for v in innovations]
            i = min(range(len(scores)), key=lambda j: scores[j] - 2*candidates[j][1])
            if scores[i] <= 16.0:
                K = P @ H.T @ invS
                state += K @ innovations[i]
                A = np.eye(4) - K @ H
                P = A @ P @ A.T + K @ R @ K.T
                observed = True
        if observed:
            last_observed = t
        values = state.tolist() if state is not None else [None]*4
        rows.append(dict(frame=int(frame), time_s=t, observed=observed,
                         **dict(zip(("x", "y", "vx", "vy"), values))))
        last_t = t
    return rows


def find_candidates(tracks, rim):
    """Найти попытки броска по движению мяча около кольца.

    Аргументы:
        tracks (list[dict]): состояния из track_ball.
        rim (np.ndarray): прямоугольник кольца [x1, y1, x2, y2].

    Возвращает:
        list[float]: возрастающие времена кандидатов в секундах.
            Используйте время наблюдаемого кадра, без интерполяции назад.

    Подавляйте повторы. Правило пересечения и численные параметры
    для базового сравнения описаны в docs/API.md.
    """
    w = float(rim[2] - rim[0])
    center = (rim[0] + rim[2]) / 2
    line = rim[1] - 0.5 * w
    candidates, previous = [], None
    for r in tracks:
        if not r["observed"] or r["y"] is None:
            continue
        if (previous is not None and previous["y"] < line <= r["y"]
                and abs(r["x"] - center) <= 1.5*w
                and (not candidates or r["time_s"] - candidates[-1] >= 1.2)):
            candidates.append(float(r["time_s"]))
        previous = r
    return candidates
