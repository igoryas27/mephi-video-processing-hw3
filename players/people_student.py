"""Часть 2: сравните признаки внешности и подключите DeepSORT.

Реализуйте три функции. Загрузка данных, метрики и видео уже готовы.
После базового запуска исследуйте ошибки и проверьте своё улучшение.
"""

import math
import numpy as np
from scipy.optimize import linear_sum_assignment
from players.people_metrics import iou


def cosine_distances(queries, gallery):
    """Вычислить косинусные расстояния между запросами и образцами.

    Аргументы:
        queries (np.ndarray): признаки запросов [Q, D].
        gallery (np.ndarray): признаки известных образцов [G, D].

    Возвращает:
        np.ndarray: расстояния [Q, G] от 0 до 2; меньше — больше сходство.

    Нормализуйте векторы, не меняя входные массивы. Нулевой вектор,
    NaN/Inf или неверная размерность должны вызывать ValueError.
    Пустые Q и G допустимы: сохраните форму результата [Q, G].
    """
    q, g = np.asarray(queries, dtype=float), np.asarray(gallery, dtype=float)
    if q.ndim != 2 or g.ndim != 2 or q.shape[1] != g.shape[1]:
        raise ValueError("Incompatible embedding shapes")
    if not np.isfinite(q).all() or not np.isfinite(g).all():
        raise ValueError("Non-finite embeddings")
    qn, gn = np.linalg.norm(q, axis=1), np.linalg.norm(g, axis=1)
    if (qn == 0).any() or (gn == 0).any():
        raise ValueError("Zero embedding")
    return np.clip(1 - (q / qn[:, None]) @ (g / gn[:, None]).T, 0, 2)


def identify_people(queries, gallery, gallery_ids, threshold=0.3):
    """Найти ближайший известный образец или ответить «неизвестно».

    Аргументы:
        queries (np.ndarray): признаки запросов [Q, D].
        gallery (np.ndarray): признаки образцов [G, D].
        gallery_ids (np.ndarray): целочисленные ID образцов [G].
        threshold (float): наибольшее допустимое расстояние.

    Возвращает:
        np.ndarray: целочисленные ID [Q]. Если ближайшее расстояние больше
            threshold или gallery пуста, верните -1 для этого запроса.

    Используйте cosine_distances. При равных расстояниях выбирайте
    первый образец. Правильные ID запросов этой функции неизвестны.
    """
    distances = cosine_distances(queries, gallery)
    ids = np.asarray(gallery_ids, dtype=int)
    if ids.shape != (distances.shape[1],):
        raise ValueError("Gallery IDs must align with gallery")
    result = np.full(distances.shape[0], -1, dtype=int)
    if distances.shape[1]:
        nearest = np.argmin(distances, axis=1)
        accepted = distances[np.arange(len(nearest)), nearest] <= threshold + 1e-12
        result[accepted] = ids[nearest[accepted]]
    return result


def track_with_deepsort(data, fps, max_age_s=1.0, cosine_threshold=0.3):
    """Сопроводить людей по готовым детекциям и признакам внешности.

    Аргументы:
        data (dict): frames — все шаги; det_frame — кадр каждой детекции;
            bbox [N, 4] — рамки xyxy; confidence [N] — уверенность;
            embeddings [N, 512] — признаки внешности.
        fps (float): частота исходного видео, до прореживания кадров.
        max_age_s (float): время ожидания трека без наблюдений, в секундах.
        cosine_threshold (float): порог сопоставления по внешности.

    Возвращает:
        list[dict]: по одному элементу {frame, time_s, tracks} на шаг.
            Формат каждого трека с примером приведён в docs/API.md.

    Используйте библиотеку deep-sort-realtime с внешними признаками.
    Выполняйте predict/update и на пустых шагах. Шаг кадров получите
    из frames (для единственного кадра примите 2). Время ожидания
    в шагах: ceil(max_age_s * fps / шаг). Разметка в data не передаётся.
    """
    from deep_sort_realtime.deepsort_tracker import DeepSort

    frames = data["frames"]
    if not len(frames):
        return []
    stride = int(frames[1] - frames[0]) if len(frames) > 1 else 2
    tracker = DeepSort(embedder=None,
                       max_age=math.ceil(max_age_s * fps / stride),
                       n_init=3, max_iou_distance=0.7,
                       max_cosine_distance=cosine_threshold, nn_budget=50)
    rows = []
    for frame in frames:
        idx = np.flatnonzero(data["det_frame"] == frame)
        detections, embeds, others = [], [], []
        for i in idx:
            x1, y1, x2, y2 = data["bbox"][i]
            if x2 <= x1 or y2 <= y1:
                continue
            detections.append(([float(x1), float(y1), float(x2-x1), float(y2-y1)],
                               float(data["confidence"][i]), "person"))
            embeds.append(data["embeddings"][i])
            others.append(int(i))
        tracks = tracker.update_tracks(detections, embeds=embeds, others=others)
        items = []
        for tr in tracks:
            observed = tr.time_since_update == 0
            box = tr.to_ltrb(orig=observed)
            valid = np.isfinite(box).all() and box[2] > box[0] and box[3] > box[1]
            items.append(dict(track_id=str(tr.track_id),
                              bbox=box.astype(float).tolist() if valid else None,
                              confirmed=bool(tr.is_confirmed()), observed=bool(observed),
                              missed_steps=int(tr.time_since_update),
                              detection_index=int(tr.get_det_supplementary()) if observed else None))
        rows.append(dict(frame=int(frame), time_s=float(frame/fps), tracks=items))
    return rows


def track_with_iou(data, fps, max_age_s=0.5, iou_threshold=0.3):
    """Реализовать простой трекер без признаков внешности и фильтра Калмана.

    Аргументы:
        data (dict): тот же формат детекций, что у track_with_deepsort.
        fps (float): частота исходного видео.
        max_age_s (float): срок хранения трека после последней детекции.
        iou_threshold (float): минимальное IoU для допустимого сопоставления.

    Возвращает:
        list[dict]: тот же формат кадров и треков, что у DeepSORT.

    Сопоставляйте последние рамки и текущие детекции один-к-одному по IoU.
    Можно использовать жадный выбор или scipy.linear_sum_assignment.
    Несопоставленная детекция создаёт новый ID. Просроченный трек удаляется
    до сопоставления; номера не переиспользуются. Пока трек ждёт наблюдения,
    сохраняйте последнюю рамку и observed=False. Все треки confirmed=True
    с создания. Признаки embeddings не используйте. IoU можно взять из
    players/people_metrics.py. Обработайте также пустые шаги и пустое видео.
    """
    rows, tracks, next_id = [], {}, 1
    for step, frame in enumerate(data["frames"]):
        t = float(frame / fps)
        idx = np.flatnonzero(data["det_frame"] == frame)
        tracks = {key: tr for key, tr in tracks.items()
                  if t - tr["last_t"] <= max_age_s + 1e-9}
        keys = list(tracks)
        assigned = {}
        if keys and len(idx):
            overlap = iou([tracks[k]["bbox"] for k in keys], data["bbox"][idx])
            # Запрещённые пары получают большой штраф, чтобы не вытеснить
            # допустимое сопоставление при выборе Hungarian.
            cost = np.where(overlap >= iou_threshold, 1-overlap, 1e6)
            ii, jj = linear_sum_assignment(cost)
            for i, j in zip(ii, jj):
                if overlap[i, j] >= iou_threshold:
                    assigned[int(idx[j])] = keys[i]
        for i in idx:
            key = assigned.get(int(i))
            if key is None:
                key, next_id = next_id, next_id + 1
            tracks[key] = dict(bbox=np.asarray(data["bbox"][i], float).tolist(),
                               last_t=t, last_step=step, detection_index=int(i))
        items = []
        for key, tr in tracks.items():
            missed = step - tr["last_step"]
            items.append(dict(track_id=str(key), bbox=tr["bbox"], confirmed=True,
                              observed=missed == 0, missed_steps=missed,
                              detection_index=tr["detection_index"] if missed == 0 else None))
        rows.append(dict(frame=int(frame), time_s=t, tracks=items))
    return rows


def player_statistics(rows, fps, image_size, grid_size=(12, 8)):
    """Рассчитать движение и карту посещений отдельно для каждого ID.

    Аргументы:
        rows (list[dict]): полная последовательность выходов трекера.
        fps (float): частота обработанных шагов (частота кеша, не исходника).
        image_size (tuple): ширина и высота исходного кадра в пикселях.
        grid_size (tuple): число столбцов и строк тепловой карты.

    Возвращает:
        dict: ключ — строковый ID; значение — словарь с observed_frames,
            observed_time_s, distance_px, mean_speed_px_s, max_speed_px_s
            и heatmap — список строк счётчиков посещений [строки, столбцы].

    Учитывайте только confirmed=True, observed=True и bbox не None.
    Положение — середина нижней стороны bbox. Время наблюдения равно
    observed_frames / fps. Путь и скорости считайте только между соседними
    шагами с наблюдением того же ID: через пропуски не соединяйте.
    Средняя скорость = суммарный путь / время этих соседних интервалов;
    без интервалов скорость 0. Для карты ограничьте точку границами кадра.
    Это статистика в плоскости изображения, не физические метры на площадке.
    """
    width, height = image_size
    cols, nrows = grid_size
    stats, previous = {}, {}
    for row in rows:
        current = {}
        for tr in row["tracks"]:
            if not tr["confirmed"] or not tr["observed"] or tr["bbox"] is None:
                continue
            key = str(tr["track_id"])
            x1, _, x2, y2 = tr["bbox"]
            point = np.array([(x1 + x2)/2, y2], dtype=float)
            item = stats.setdefault(key, dict(observed_frames=0, distance_px=0.0,
                                              max_speed_px_s=0.0, intervals=0,
                                              heatmap=np.zeros((nrows, cols), int)))
            item["observed_frames"] += 1
            c = int(np.clip(point[0]/width*cols, 0, cols-1))
            r = int(np.clip(point[1]/height*nrows, 0, nrows-1))
            item["heatmap"][r, c] += 1
            if key in previous:
                distance = float(np.linalg.norm(point - previous[key]))
                item["distance_px"] += distance
                item["intervals"] += 1
                item["max_speed_px_s"] = max(item["max_speed_px_s"], distance*fps)
            current[key] = point
        previous = current
    for item in stats.values():
        item["observed_time_s"] = item["observed_frames"]/fps
        intervals = item.pop("intervals")
        item["mean_speed_px_s"] = item["distance_px"]*fps/intervals if intervals else 0.0
        item["heatmap"] = item["heatmap"].tolist()
    return stats
