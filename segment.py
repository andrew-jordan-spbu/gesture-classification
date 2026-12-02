"""Сегментация руки на кадре.

Шаги (функция segment):
1. Кадр уменьшается до ширины WORK_W.
2. Маска кожи (skin_mask).
   - Локальный баланс белого по гипотезе «серого мира» (gray_world): цвет освещения
     в каждой точке — средний цвет ненасыщенных пикселей в широкой окрестности, каждый
     канал делится на свою оценку. Тёплый свет окрашивает сцену (бежевая стена по Cr почти
     как кожа), а лампа сбоку освещает стену неравномерно; после баланса различие
     «кожа краснее фона» остаётся, а оттенок и перепад освещения уходят.
   - Два прохода: найденная в первом проходе кожа исключается из оценки освещения во
     втором — иначе светлая рука сама входит в «серое» и баланс гасит её цвет.
   - Слишком красные относительно сцены пиксели (R > e^RG_MAX * G — красная дверь) не
     участвуют ни в пороге, ни в маске: иначе Оцу отделяет их от всего кадра вместе с рукой.
   - Порог Оцу по каналу Cr пространства YCrCb (не ниже CR_MIN_THR), затем раскрытие
     (шум) и закрытие (мелкие разрывы).
   - Если в маске есть крупные области, которые заведомо не рука (по среднему цвету не
     кожа или проходят через весь кадр — дверь, плечо у камеры), их пиксели убираются из
     гистограммы и порог считается заново: такие области тянут порог вверх, и светлая
     кисть под него не попадает.
3. Выбор руки (select_hand): самая крупная связная область кожи (рука обычно ближе к
   камере, чем лицо). Не рассматриваются области, которые по среднему цвету не кожа,
   и области, проходящие через весь кадр от края до края (плечо у камеры, дверь).
   Если крупных областей несколько, каскады Хаара (Виола—Джонс) ищут лицо, и область,
   пересекающаяся с лицом, исключается. Каскады есть в пакете opencv-contrib-python;
   без него остаётся правило «самая крупная область».
   Если рука слилась с лицом в одну область (merged_face), лицо вырезается эллипсом
   и рука выбирается заново.
   Если рядом с рукой (щель до BRIDGE_GAP px) есть ещё крупная область кожи — кисть,
   отрезанная ремешком часов или браслетом, — области соединяются мостом.
4. Уточнение по собственному цвету руки (refine_hand): гауссианы цвета кожи (ядро руки)
   и фона (кольцо вокруг) в цветности log(R/G), log(B/G), не зависящей от яркости;
   пиксели рядом с рукой относятся к ближайшей модели. Так в руку возвращаются ладонь
   и запястье в тени.
5. Центр ладони и её радиус r: максимум distance transform. Если видно, откуда рука
   входит в кадр (край кадра или граница с тёмным рукавом), центр ищется по профилю
   толщины вдоль руки: от дальнего конца (кончиков пальцев) толщина растёт до ладони,
   падает на запястье и снова растёт на предплечье, которое ближе к камере может быть
   толще кисти. Ладонь — первый пик перед провалом запястья.
6. Отрезание предплечья (cut_forearm). Вырезаем круг радиуса CUT_R*r вокруг центра ладони
   и смотрим на оставшиеся выступы. Пальцы тонкие, предплечье толстое (> FOREARM_THICK*r)
   и либо уходит за край кадра, либо упирается в рукав (за его концом темнее фона).
   Такой выступ удаляем.
   Если центр ладони попал на предплечье (ядро касается края, а вдали от края есть
   толстый выступ — это кисть), переносим центр в этот выступ и повторяем.
7. Заливка теневых дырок (fill_shadow_holes): дырка, которая по цвету ближе к коже, чем
   к фону, — тень в щели между согнутыми пальцами; её заливаем. Дырка, сквозь которую
   виден фон (кольцо «ОК»), остаётся.
8. Проверка кандидата: если оставшаяся кисть упирается в край кадра на длине больше
   BORDER_CUT*r, это не рука с жестом (например, плечо у камеры) — шаги 3–7 повторяются
   для следующей по размеру области кожи, если она не меньше CAND_MIN_FRAC от первой
   и не лицо. Всего пробуется до MAX_CANDIDATES областей; если не подошла ни одна,
   возвращается первая.
"""
import cv2
import numpy as np

# кадр
WORK_W = 640            # ширина, до которой уменьшаем кадр

# маска кожи
CR_MIN_THR = 130        # нижняя граница порога по Cr после баланса белого (защита, если руки нет)
WB_SAT_PCT = 80         # баланс белого — по 80% наименее насыщенных пикселей
WB_SKIN_MARGIN = 15     # px: на столько расширяем найденную кожу, исключая её из оценки освещения
WB_SIGMA = 0.15         # ширина окна оценки освещения (СКО гауссианы, доля ширины кадра)
RG_MAX = 1.0            # log(R/G) после баланса белого выше — не кожа: слишком красное (R > 2.7 G; у кожи < 0.9)
# адаптивная ось цветности (когда рука отличается от фона не краснотой)
AXIS_ANGLES = (-60, -45, -30, -15, 0, 15, 30, 45, 60, 75)  # направления в плоскости (log R/G, log B/G), град.
AXIS_GAIN = 0.1         # берём другую ось вместо Cr, если доля межклассовой дисперсии больше на столько
AXIS_MIN_ANGLE = 45     # ...и она повёрнута к синему хотя бы на столько: оси ближе к красному Cr и так видит
AXIS_STRONG_GAIN = 0.15 # ...или выигрыш так велик, что Cr явно не справился (тогда угол любой)
AXIS_MAX_FRAC = 0.45    # по другой оси «кожа» — меньшая часть кадра
AXIS_MIN_SEP = 0.1      # и отличается от остального кадра хотя бы на столько (в единицах log)
AXIS_STEP = 3           # ось и η считаем по каждому 3-му пикселю по обеим осям: в 9 раз быстрее, порог тот же
AXIS_MIN_Y = 40         # тёмные пиксели (рукав) не участвуют ни в выборе оси, ни в маске: их цветность шумная

# выбор руки
MIN_AREA_FRAC = 0.005   # минимальная доля кадра для области-кандидата
BG_COMP_MIN = -0.6      # область со средним log(B/G) после баланса белого ниже — не рука (у руки -0.1...-0.45, у рыжей двери -0.8)
FACE_SECOND_FRAC = 0.3  # ищем лицо, если вторая область кожи >= этой доли от первой
FACE_OVERLAP = 0.3      # область — лицо, если такая её доля внутри найденного лица
FACE_SCALE = 0.5        # лица ищем на кадре, уменьшенном вдвое (быстрее в ~4 раза)
FACE_MERGE_MIN = 100    # px: лицо, слившееся с рукой, ищем от такого размера (крупные масштабы — в разы быстрее)
FACE_MERGE_SKIN = 0.5   # лицо слилось с кандидатом, если такая доля рамки лица — кожа кандидата
FACE_MIN_NEIGHBORS = 8  # строже стандартных 5: профильный каскад иначе срабатывает на руках
BRIDGE_GAP = 20         # px: максимальная щель (ремешок часов), через которую соединяем
BRIDGE_MIN_FRAC = 0.4   # соединяем области не меньше этой доли от руки (часть за ремешком ~0.6, обрывки шарфа <= 0.21)
MAX_CANDIDATES = 3      # сколько областей кожи пробуем как руку
CAND_MIN_FRAC = 0.25    # следующая область должна быть не меньше этой доли от первой
BORDER_CUT = 1.0        # кисть, касающаяся края кадра на длине больше r, обрезана кадром — не рука

# уточнение по цвету руки
REFINE_RING = 0.3       # окрестность руки (в r), в которой работает уточнение по цвету
REFINE_MAX_D2 = 16.0    # и не дальше 4 сигм от цвета ядра руки

# ладонь и предплечье
CUT_R = 1.6             # радиус круга вокруг ладони, за которым ищем предплечье (в r)
FOREARM_THICK = 0.55    # выступ толще этого (в r) считаем предплечьем
SLEEVE_DARK = 0.75      # «рукав» — темнее, чем SLEEVE_DARK * медиана яркости фона
PROFILE_BIN = 4         # px: шаг профиля толщины вдоль руки
PROFILE_DIP = 0.88      # провал запястья: толщина ниже этой доли от пика ладони
CONTACT_MIN = 25        # px: минимальная длина границы с рукавом
SLEEVE_MIN_AREA = 0.02  # рукав — тёмная область не меньше этой доли кадра (не ремешок часов)

# дырки
HOLE_SKIN_T = 0.3       # дырка, по цвету ближе к коже, чем это (0 — фон, 1 — кожа), — тень, заливаем

_K5 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))

_CASCADES = None


def face_cascades():
    """Каскады Хаара для лица анфас и в профиль (None, если OpenCV без contrib)."""
    global _CASCADES
    if _CASCADES is None:
        _CASCADES = []
        if hasattr(cv2, "CascadeClassifier") and hasattr(cv2, "data"):
            for name in ("haarcascade_frontalface_default.xml", "haarcascade_profileface.xml"):
                c = cv2.CascadeClassifier(cv2.data.haarcascades + name)
                if not c.empty():
                    _CASCADES.append((name, c))
    return _CASCADES


def detect_faces(bgr, min_size=40):
    """Прямоугольники лиц (x, y, w, h): анфас, профиль и профиль на отражённом кадре.

    Ищем на кадре, уменьшенном вдвое (FACE_SCALE): каскады — самая дорогая часть кадра,
    а лицо, которое может помешать руке, всё равно крупное.
    """
    small = cv2.resize(bgr, None, fx=FACE_SCALE, fy=FACE_SCALE, interpolation=cv2.INTER_AREA)
    gray = cv2.equalizeHist(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY))
    w_img = gray.shape[1]
    ms = int(round(min_size * FACE_SCALE))
    boxes = []
    for name, casc in face_cascades():
        for (x, y, w, h) in casc.detectMultiScale(gray, 1.1, FACE_MIN_NEIGHBORS, minSize=(ms, ms)):
            boxes.append((x, y, w, h))
        if "profile" in name:
            for (x, y, w, h) in casc.detectMultiScale(cv2.flip(gray, 1), 1.1, FACE_MIN_NEIGHBORS, minSize=(ms, ms)):
                boxes.append((w_img - x - w, y, w, h))
    return [tuple(int(round(v / FACE_SCALE)) for v in b) for b in boxes]


def face_rect(shape, box):
    """Маска прямоугольника лица с запасом: лоб, подбородок и шея — тоже кожа."""
    x, y, w, h = box
    m = np.zeros(shape, np.uint8)
    cv2.rectangle(m, (int(x - 0.2 * w), int(y - 0.2 * h)), (int(x + 1.2 * w), int(y + 1.5 * h)), 255, -1)
    return m


def face_ellipse(shape, box):
    """Эллипс, вписанный в face_rect: лицо с подбородком и шеей. Его вырезаем из руки, слившейся
    с лицом, — в отличие от прямоугольника он не срезает пальцы, зашедшие в углы рамки."""
    x, y, w, h = box
    m = np.zeros(shape, np.uint8)
    cx, cy = x + 0.5 * w, y + 0.65 * h
    cv2.ellipse(m, (int(cx), int(cy)), (int(0.7 * w), int(0.85 * h)), 0, 0, 360, 255, -1)
    return m


def merged_face(cand, bgr, margin=20):
    """Маска лица, которое входит в область-кандидат, или None.

    Если рука касается лица или стоит вплотную к нему, кожа руки и лица — одна связная
    область. Тогда центр ладони может оказаться на лице, а кисть отрезается как «предплечье».
    Ищем лицо каскадами только в рамке кандидата и только крупное (FACE_MERGE_MIN):
    так это в несколько раз дешевле поиска по всему кадру. Лицо считается слившимся,
    если не меньше FACE_MERGE_SKIN его рамки — кожа кандидата.
    """
    x, y, w, h = cv2.boundingRect(cand)
    H, W = cand.shape
    x0, y0 = max(x - margin, 0), max(y - margin, 0)
    x1, y1 = min(x + w + margin, W), min(y + h + margin, H)
    if min(x1 - x0, y1 - y0) < FACE_MERGE_MIN:
        return None
    out = None
    for (fx, fy, fw, fh) in detect_faces(bgr[y0:y1, x0:x1], min_size=FACE_MERGE_MIN):
        box = (fx + x0, fy + y0, fw, fh)
        inner = cand[box[1]:box[1] + fh, box[0]:box[0] + fw]
        if inner.size and np.count_nonzero(inner) >= FACE_MERGE_SKIN * fw * fh:
            r = face_ellipse(cand.shape, box)
            out = r if out is None else out | r
    return out


def background_brightness(bgr, skin):
    """Канал яркости V и медианная яркость всего, что не кожа."""
    V = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)[..., 2]
    rest = V[skin == 0]
    return V, float(np.median(rest)) if rest.size else 255.0


def far_end_dark(part, hand, V, bg_v, c, r):
    """Упирается ли выступ part в тёмное (рукав): яркость сразу за его дальним концом."""
    ys, xs = np.nonzero(part)
    reach = np.hypot(xs - c[0], ys - c[1]).max() / r
    band = (cv2.dilate(part.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0) & (hand == 0)
    by, bx = np.nonzero(band)
    far = np.hypot(bx - c[0], by - c[1]) / r > reach - 0.5
    if not far.any():
        return False
    return float(V[by[far], bx[far]].mean()) < SLEEVE_DARK * bg_v


def resize_work(bgr, width=WORK_W):
    h, w = bgr.shape[:2]
    if w == width:
        return bgr
    return cv2.resize(bgr, (width, int(round(h * width / w))), interpolation=cv2.INTER_AREA)


def chroma(bgr):
    """Цветность, не зависящая от яркости: log(R/G) и log(B/G), сглаженные."""
    f = bgr.astype(np.float32) + 1.0
    rg = cv2.GaussianBlur(np.log(f[..., 2] / f[..., 1]), (5, 5), 0)
    bg = cv2.GaussianBlur(np.log(f[..., 0] / f[..., 1]), (5, 5), 0)
    return rg, bg


def gray_world(bgr, exclude=None):
    """Локальный баланс белого по гипотезе «серого мира».

    Тёплый свет окрашивает сцену: бежевая стена становится по Cr почти как кожа.
    К тому же освещение неравномерно (лампа сбоку): одна часть стены теплее другой,
    и общий для кадра баланс белого этот перепад не убирает. Поэтому цвет освещения
    оцениваем в каждой точке — как средний цвет ненасыщенных пикселей вокруг неё
    (нормированная свёртка с широким гауссовым окном, WB_SIGMA от ширины кадра),
    и делим каждый канал на свою оценку. Ненасыщенные — WB_SAT_PCT% наименее
    насыщенных пикселей кадра: рука и яркие предметы в оценку освещения не входят.
    """
    h, w = bgr.shape[:2]
    s = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)[..., 1]
    hist = np.cumsum(cv2.calcHist([s], [0], None, [256], [0, 256]).ravel())
    wgt = (s <= int(np.searchsorted(hist, hist[-1] * WB_SAT_PCT / 100))).astype(np.float32)
    if exclude is not None:
        wgt[exclude > 0] = 0
    # считаем на уменьшенном в 8 раз кадре: освещение меняется плавно
    sm = (max(w // 8, 1), max(h // 8, 1))
    f = cv2.resize(bgr, sm, interpolation=cv2.INTER_AREA).astype(np.float32)
    ws = cv2.resize(wgt, sm, interpolation=cv2.INTER_AREA)
    sig = WB_SIGMA * sm[0]
    num = cv2.GaussianBlur(f * ws[..., None], (0, 0), sig)
    den = cv2.GaussianBlur(ws, (0, 0), sig)[..., None] + 1e-3
    ill = cv2.resize(num / den, (w, h), interpolation=cv2.INTER_LINEAR) + 1.0
    gain = ill.mean(axis=2, keepdims=True) / ill
    return np.clip(bgr.astype(np.float32) * gain, 0, 255).astype(np.uint8)


def _otsu(vals, bins=256):
    """Порог Оцу по вещественным значениям и доля межклассовой дисперсии η = σ²_B / σ²."""
    lo, hi = np.percentile(vals[::8] if vals.size > 8000 else vals, [0.5, 99.5])  # границы — по выборке, быстрее
    if hi - lo < 1e-6:
        return float(lo), 0.0
    hist, edges = np.histogram(np.clip(vals, lo, hi), bins=bins, range=(lo, hi))
    mids = (edges[:-1] + edges[1:]) / 2
    w = hist / hist.sum()
    w0 = np.cumsum(w)
    m0 = np.cumsum(w * mids)
    mt = m0[-1]
    with np.errstate(divide="ignore", invalid="ignore"):
        sb = (mt * w0 - m0) ** 2 / (w0 * (1 - w0))
    sb[~np.isfinite(sb)] = 0
    i = int(np.argmax(sb))
    var = float((w * (mids - mt) ** 2).sum())
    return float(edges[i + 1]), float(sb[i] / var) if var > 0 else 0.0


def skin_axis(wb, allowed):
    """Ось цветности, вдоль которой кадр лучше всего делится на «кожу» и фон.

    Обычно кожа краснее фона, и хватает канала Cr. Но бывает иначе: руку подсвечивает
    холодный экран ноутбука, а стену — тёплая лампа. Тогда после баланса белого рука
    по Cr как стена и отличается от неё синевой (log(B/G) выше). Перебираем направления
    в плоскости (log R/G, log B/G) и для каждого считаем порог Оцу и долю межклассовой
    дисперсии η. «Кожа» — сторона с большей проекцией, она должна быть меньшей частью
    кадра (рука, а не стена). Возвращает (угол в градусах, порог, η) или None.
    Всё считается по каждому AXIS_STEP-му пикселю: для порога и η этого достаточно.
    """
    st = AXIS_STEP
    small = np.ascontiguousarray(wb[::st, ::st])
    rg, bg = chroma(small)
    y = cv2.cvtColor(small, cv2.COLOR_BGR2YCrCb)[..., 0]
    ok = allowed[::st, ::st] & (y > AXIS_MIN_Y)
    if np.count_nonzero(ok) < 500:
        return None
    u, v = rg[ok], bg[ok]
    best = None
    for a in AXIS_ANGLES:
        t = np.deg2rad(a)
        proj = np.cos(t) * u + np.sin(t) * v
        thr, eta = _otsu(proj)
        hi = proj > thr
        frac = hi.mean()
        if not (0.01 < frac <= AXIS_MAX_FRAC):
            continue
        if proj[hi].mean() - proj[~hi].mean() < AXIS_MIN_SEP:
            continue
        if best is None or eta > best[2]:
            best = (a, thr, eta)
    return best


def _skin_from_wb(wb, exclude=None):
    """Маска кожи по кадру после баланса белого и использованный порог.

    Основной вариант — порог Оцу по Cr. Если вдоль другой оси цветности (skin_axis) кадр
    делится на два класса заметно лучше (η больше на AXIS_GAIN) и эта ось повёрнута к синему
    (угол >= AXIS_MIN_ANGLE), берём её: в этом кадре рука отличается от фона не краснотой.
    Оси ближе к красному берём, только если выигрыш очень большой (AXIS_STRONG_GAIN):
    при небольшом выигрыше Cr такую руку и так находит, а по другой оси теряются пальцы
    в тени (у них падает насыщенность, а не только краснота). Возвращает (маска, порог, угол оси или None для Cr).
    exclude — пиксели, которые не участвуют ни в пороге, ни в маске.
    """
    cr = cv2.GaussianBlur(cv2.cvtColor(wb, cv2.COLOR_BGR2YCrCb)[..., 1], (5, 5), 0)
    g, r = wb[..., 1].astype(np.float32) + 1.0, wb[..., 2].astype(np.float32) + 1.0
    allowed = r <= np.exp(RG_MAX) * g
    if exclude is not None:
        allowed &= exclude == 0
    vals = cr[allowed]
    if vals.size < 100:
        return np.zeros(cr.shape, np.uint8), float(CR_MIN_THR), None
    thr, _ = cv2.threshold(vals.reshape(-1, 1), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    thr = max(thr, CR_MIN_THR)
    st = AXIS_STEP  # η по Cr — для сравнения с другими осями
    _, eta_cr = _otsu(cr[::st, ::st][allowed[::st, ::st]].astype(np.float32))
    mask, angle = (cr > thr) & allowed, None
    alt = skin_axis(wb, allowed)
    if alt is not None and (alt[2] > eta_cr + AXIS_STRONG_GAIN
                            or (alt[0] >= AXIS_MIN_ANGLE and alt[2] > eta_cr + AXIS_GAIN)):
        angle, thr, _ = alt
        t = np.deg2rad(angle)
        rg, bg = chroma(wb)
        y = cv2.cvtColor(wb, cv2.COLOR_BGR2YCrCb)[..., 0]
        # тёмные пиксели (чёрный рукав) не берём: их цветность — шум, в холодном свете синеватый
        mask = (np.cos(t) * rg + np.sin(t) * bg > thr) & allowed & (y > AXIS_MIN_Y)
    mask = np.where(mask, 255, 0).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, _K5)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, _K5)
    return mask, thr, angle


def not_hand_regions(mask, bg):
    """Области маски, которые заведомо не рука: по среднему цвету не кожа (рыжее дерево:
    log(B/G) < BG_COMP_MIN) или проходят через весь кадр от края до края (дверь, плечо
    у камеры). bg — log(B/G) кадра после баланса белого. Возвращает их маску (0/255)."""
    n, lab, st, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if n <= 1:
        return np.zeros_like(mask)
    H, W = mask.shape
    bad = np.zeros(n, bool)
    for i in range(1, n):
        if st[i, cv2.CC_STAT_AREA] < MIN_AREA_FRAC * mask.size:
            continue
        x, y, w, h = st[i, :4]
        through = (y <= 1 and y + h >= H - 1) or (x <= 1 and x + w >= W - 1)
        bad[i] = through or bg[lab == i].mean() < BG_COMP_MIN
    return np.where(bad[lab], 255, 0).astype(np.uint8)


def skin_mask(bgr, return_wb=False):
    """Бинарная маска кожи и использованный порог по Cr (после баланса белого).

    Два прохода. Первый: локальный баланс белого и порог — грубая маска кожи. Второй:
    освещение оценивается заново без этой кожи (с запасом WB_SKIN_MARGIN px), иначе
    светлая рука сама входит в оценку «серого» и баланс белого гасит её цвет; затем
    порог по Cr заново.
    Пиксели слишком красные для кожи (красная дверь, R > e^RG_MAX * G относительно сцены)
    не участвуют ни в пороге Оцу, ни в маске: иначе Оцу отделяет их от всего кадра
    вместе с рукой. Если после порога есть крупные области, которые заведомо не рука
    (not_hand_regions), порог считается заново без них.
    С return_wb=True возвращает ещё кадр после баланса белого и его log(B/G).
    """
    mask, _, _ = _skin_from_wb(gray_world(bgr))
    k = 2 * WB_SKIN_MARGIN + 1
    wb = gray_world(bgr, exclude=cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))))
    mask, thr, angle = _skin_from_wb(wb)
    _, wb_bg = chroma(wb)
    # крупные области, которые заведомо не рука (дверь, плечо у камеры), убираем из гистограммы
    # и считаем порог заново: иначе они тянут порог Оцу вверх, и светлая кисть под него не попадает
    bad = not_hand_regions(mask, wb_bg)
    if bad.any():
        mask, thr, angle = _skin_from_wb(wb, exclude=cv2.dilate(bad, _K5))
    return (mask, thr, wb, wb_bg, angle) if return_wb else (mask, thr)


def refine_hand(hand, bgr):
    """Уточнение руки по её собственному цвету (адаптивная модель кожи).

    Цвет кожи в кадре оцениваем по ядру найденной руки, цвет фона — по кольцу вокруг неё;
    оба — гауссианы в цветности (log R/G, log B/G), которая не зависит от яркости.
    Пиксель рядом с рукой относим к коже, если он ближе к модели кожи, чем к модели фона
    (квадратичный дискриминант). Так возвращаются ладонь и запястье в тени, у которых Cr
    падает до уровня бежевой стены, и отсекается стена, если порог по Cr её захватил.
    """
    r = cv2.distanceTransform(hand, cv2.DIST_L2, 5).max()
    k = int(max(REFINE_RING * r, 10)) | 1
    # всё считаем в прямоугольнике вокруг руки — так в несколько раз быстрее
    x, y, w, h = cv2.boundingRect(hand)
    H, W = hand.shape
    x0, y0, x1, y1 = max(x - k - 3, 0), max(y - k - 3, 0), min(x + w + k + 3, W), min(y + h + k + 3, H)
    hb = hand[y0:y1, x0:x1]
    rg, bg = chroma(bgr[y0:y1, x0:x1])
    X = np.dstack([rg, bg]).astype(np.float64)
    core = cv2.erode(hb, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
    roi = cv2.dilate(hb, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * k + 1, 2 * k + 1)))
    ring = (roi > 0) & (cv2.dilate(hb, _K5) == 0)
    if np.count_nonzero(core) < 200 or np.count_nonzero(ring) < 200:
        return hand

    def gauss(mask):
        v = X[mask]
        cov = np.cov(v.T) + np.eye(2) * 1e-4
        return v.mean(0), np.linalg.inv(cov), np.log(np.linalg.det(cov))

    def score(m):  # -2 log правдоподобия (без константы)
        mu, icov, logdet = m
        d = X - mu
        return np.einsum("...i,ij,...j->...", d, icov, d) + logdet

    s_skin, s_bg = score(gauss(core > 0)), score(gauss(ring))
    new = np.where((roi > 0) & (s_skin < s_bg) & (s_skin < REFINE_MAX_D2), 255, 0).astype(np.uint8)
    new = cv2.morphologyEx(new, cv2.MORPH_OPEN, _K5)
    new = cv2.morphologyEx(new, cv2.MORPH_CLOSE, _K5)
    # оставляем только то, что связано с ядром руки
    n, lab, _, _ = cv2.connectedComponentsWithStats(new | core, connectivity=8)
    keep = np.unique(lab[core > 0])
    keep = keep[keep > 0]
    out = np.zeros_like(hand)
    out[y0:y1, x0:x1] = np.where(np.isin(lab, keep), 255, 0)
    return out if np.count_nonzero(out) >= 0.5 * np.count_nonzero(hand) else hand


def select_hand(skin, bgr, faces=None, bg=None):
    """Область кожи, которая является рукой: самая крупная, но не лицо.

    faces — функция без аргументов, возвращающая лица (чтобы искать их не больше раза за кадр);
    bg — log(B/G) кадра после баланса белого (чтобы не считать заново).
    """
    n, lab, st, _ = cv2.connectedComponentsWithStats(skin, connectivity=8)
    if n <= 1:
        return None
    order = [i for i in np.argsort(-st[1:, cv2.CC_STAT_AREA]) + 1
             if st[i, cv2.CC_STAT_AREA] >= MIN_AREA_FRAC * skin.size]
    if not order:
        return None
    # не рука: по среднему цвету не кожа (рыжая дверь, мебель) ...
    if bg is None:
        _, bg = chroma(gray_world(bgr))
    order = [i for i in order if bg[lab == i].mean() >= BG_COMP_MIN] or order
    # ... или проходит через весь кадр от края до края (плечо у камеры, дверь):
    # у руки с видимой кистью один конец — кончики пальцев — внутри кадра
    H, W = skin.shape

    def through(i):
        x, y, w, h = st[i, :4]
        return (y <= 1 and y + h >= H - 1) or (x <= 1 and x + w >= W - 1)

    order = [i for i in order if not through(i)] or order
    if len(order) > 1 and st[order[1], cv2.CC_STAT_AREA] >= FACE_SECOND_FRAC * st[order[0], cv2.CC_STAT_AREA]:
        faces = (faces or (lambda: detect_faces(bgr)))()
        if faces:
            face = np.zeros(skin.shape, np.uint8)
            for (x, y, w, h) in faces:
                cv2.rectangle(face, (int(x - 0.2 * w), int(y - 0.2 * h)),
                              (int(x + 1.2 * w), int(y + 1.5 * h)), 255, -1)
            not_face = [i for i in order
                        if np.count_nonzero((lab == i) & (face > 0)) < FACE_OVERLAP * st[i, cv2.CC_STAT_AREA]]
            if not_face:
                order = not_face
    hand = np.where(lab == order[0], 255, 0).astype(np.uint8)
    return bridge_parts(hand, [np.where(lab == i, 255, 0).astype(np.uint8) for i in order[1:]
                               if st[i, cv2.CC_STAT_AREA] >= BRIDGE_MIN_FRAC * st[order[0], cv2.CC_STAT_AREA]])


def bridge_parts(hand, others):
    """Присоединяет к руке области, отделённые узкой щелью (ремешок часов, браслет)."""
    for part in others:
        d_hand = cv2.distanceTransform(np.where(hand > 0, 0, 255).astype(np.uint8), cv2.DIST_L2, 5)
        gap = float(d_hand[part > 0].min())
        if gap > BRIDGE_GAP:
            continue
        d_part = cv2.distanceTransform(np.where(part > 0, 0, 255).astype(np.uint8), cv2.DIST_L2, 5)
        bridge = (d_hand <= gap + 2) & (d_part <= gap + 2) & (d_hand + d_part <= gap + 3)
        hand = np.where((hand > 0) | (part > 0) | bridge, 255, 0).astype(np.uint8)
    return hand


def largest_component(mask):
    """Самая крупная связная область (или None, если ничего достаточно крупного)."""
    n, lab, st, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if n <= 1:
        return None
    i = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
    if st[i, cv2.CC_STAT_AREA] < MIN_AREA_FRAC * mask.size:
        return None
    return np.where(lab == i, 255, 0).astype(np.uint8)


def palm(mask, search=None):
    """Центр ладони (x, y) и радиус r — максимум distance transform.

    search — необязательная маска области, в которой ищем максимум.
    """
    dist = cv2.distanceTransform(mask, cv2.DIST_L2, 5)
    score = dist if search is None else np.where(search > 0, dist, 0)
    _, _, _, c = cv2.minMaxLoc(score)
    return c, float(dist[c[1], c[0]])


def entry_candidates(hand, V, bg_v):
    """Где рука может входить в кадр.

    Если рука касается края кадра — это край. Иначе кандидаты — два геодезических конца
    руки (самая дальняя по маске точка от ладони и самая дальняя от неё): кончики пальцев
    или кулак с одной стороны и локоть или обрубок у рукава с другой. Какой из них вход,
    решает palm_search_region.
    """
    seeds = np.zeros_like(hand)
    seeds[:2], seeds[-2:], seeds[:, :2], seeds[:, -2:] = hand[:2], hand[-2:], hand[:, :2], hand[:, -2:]
    if seeds.any():
        return [seeds]
    D = cv2.distanceTransform(hand, cv2.DIST_L2, 5)
    _, _, _, p0 = cv2.minMaxLoc(D)
    ends = []
    start = np.zeros_like(hand)
    cv2.circle(start, p0, 3, 255, -1)
    for _ in range(2):
        G = geodesic(hand, start & hand)
        if G is None:
            return []
        _, _, _, far = cv2.minMaxLoc(np.where(hand > 0, G, -1).astype(np.float32))
        start = np.zeros_like(hand)
        cv2.circle(start, far, 6, 255, -1)
        ends.append(start & hand)
    return ends


def geodesic(mask, seeds, scale=4):
    """Геодезическое расстояние (px) от seeds внутри маски — волной дилатаций на уменьшенной маске."""
    h, w = mask.shape
    # INTER_AREA + «> 0»: пиксель — рука, если покрыт хоть частично, иначе тонкие пальцы
    # отрываются от руки при уменьшении и волна до них не доходит
    sm = cv2.resize(mask, (w // scale, h // scale), interpolation=cv2.INTER_AREA) > 0
    sd = cv2.resize(seeds, (w // scale, h // scale), interpolation=cv2.INTER_AREA) > 0
    G = np.full(sm.shape, -1, np.int32)
    cur = (sd & sm).astype(np.uint8)
    if not cur.any():
        return None
    G[cur > 0] = 0
    k = np.ones((3, 3), np.uint8)
    step = 0
    while True:
        step += 1
        nxt = cv2.dilate(cur, k) & sm.astype(np.uint8)
        new = (nxt > 0) & (G < 0)
        if not new.any():
            break
        G[new] = step
        cur = nxt
    G = cv2.resize(G.astype(np.float32), (w, h), interpolation=cv2.INTER_NEAREST) * scale
    G[(mask > 0) & (G < 0)] = G.max()   # мелкие участки, потерянные при уменьшении
    return G


def thickness_profile(hand, seeds, D):
    """Толщина руки (максимум distance transform) по шагам от дальнего от seeds конца."""
    G = geodesic(hand, seeds)
    if G is None:
        return None, None
    inside = hand > 0
    t = ((G.max() - G[inside]) // PROFILE_BIN).astype(int)
    f = np.zeros(t.max() + 1)
    np.maximum.at(f, t, D[inside])
    return np.convolve(f, np.ones(3) / 3, mode="same"), t


def thin_start(f):
    """Сколько шагов от дальнего конца толщина ниже половины максимума (пальцы — долго, локоть — сразу)."""
    return int(np.argmax(f >= 0.5 * f.max()))


def first_dip(f):
    """Индекс провала запястья после первого пика толщины и сам пик (None, если провала нет)."""
    peak = 0.0
    for i, v in enumerate(f):
        if v > peak:
            peak = v
        elif peak >= 0.5 * f.max() and v < PROFILE_DIP * peak:
            return i, peak
    return None, peak


def sleeve_near(seeds, hand, V, bg_v, radius):
    """Доля кольца вокруг точки входа, занятая крупной тёмной областью (рукав)."""
    ys, xs = np.nonzero(seeds)
    ring = np.zeros_like(hand)
    cv2.circle(ring, (int(xs.mean()), int(ys.mean())), max(int(radius), 8), 255, 3)
    ring = (ring > 0) & (hand == 0)
    if not ring.any():
        return 0.0
    dark = ((V < SLEEVE_DARK * bg_v) & (hand == 0)).astype(np.uint8)
    nd, dlab, dst, _ = cv2.connectedComponentsWithStats(dark, connectivity=8)
    big = [i for i in range(1, nd) if dst[i, cv2.CC_STAT_AREA] >= SLEEVE_MIN_AREA * dark.size]
    return float(np.isin(dlab[ring], big).mean())


def palm_search_region(hand, V, bg_v):
    """(seeds, область поиска ладони) по профилю толщины вдоль руки.

    Если рука касается края кадра, вход — край. Иначе вход — один из двух концов руки,
    выбранный голосованием по трём признакам (голос засчитывается при явной разнице):
      1) противоположный конец начинается тонко (пальцы, а не локоть);
      2) первый «пик + провал» от противоположного конца короткий относительно толщины
         (кисть ~2r, а не предплечье);
      3) у входа рукав (крупная тёмная область).
    Ладонь — первый пик толщины от дальнего конца перед провалом запястья.
    """
    cands = entry_candidates(hand, V, bg_v)
    if not cands:
        return None, None
    D = cv2.distanceTransform(hand, cv2.DIST_L2, 5)
    info = []
    for seeds in cands:
        f, t = thickness_profile(hand, seeds, D)
        if f is None:
            continue
        i, peak = first_dip(f)
        info.append({"seeds": seeds, "f": f, "t": t, "thin": thin_start(f),
                     "ratio": (i * PROFILE_BIN / peak) if i is not None else np.inf,
                     "sleeve": sleeve_near(seeds, hand, V, bg_v, 0.6 * D.max())})
    if not info:
        return None, None
    if len(info) == 1:
        best = info[0]
    else:
        a, b = info
        votes = 0  # > 0 — за a, < 0 — за b
        hi, lo = max(a["thin"], b["thin"]), min(a["thin"], b["thin"])
        if hi >= 10 and hi >= 1.5 * max(lo, 1):
            votes += 1 if a["thin"] > b["thin"] else -1
        if abs(a["ratio"] - b["ratio"]) > 1.0:
            votes += 1 if a["ratio"] < b["ratio"] else -1
        if (a["sleeve"] >= 0.3) != (b["sleeve"] >= 0.3):
            votes += 1 if a["sleeve"] >= 0.3 else -1
        if votes == 0:  # ничья: сначала тонкость, потом длина
            votes = int(np.sign(a["thin"] - b["thin"]))
            if votes == 0 and a["ratio"] != b["ratio"]:
                votes = 1 if a["ratio"] < b["ratio"] else -1
        best = a if votes >= 0 else b
    i, _ = first_dip(best["f"])
    if i is None:
        return best["seeds"], None
    region = np.zeros_like(hand)
    region[hand > 0] = np.where(best["t"] <= i, 255, 0)
    return best["seeds"], region


def touches_border(mask, margin=2):
    return bool(mask[:margin].any() or mask[-margin:].any()
                or mask[:, :margin].any() or mask[:, -margin:].any())


def cut_forearm(hand, V=None, bg_v=None):
    """Удаляет предплечье. Возвращает (маска руки, маска удалённого, центр, r).

    V, bg_v — яркость кадра и фона (для проверки «упирается в рукав»); без них
    удаляются только толстые выступы, уходящие за край кадра.
    """
    seeds, search = palm_search_region(hand, V, bg_v) if V is not None else (None, None)
    rescued = search is not None
    for _ in range(3):
        c, r = palm(hand, search)
        outside = hand.copy()
        cv2.circle(outside, (int(c[0]), int(c[1])), int(CUT_R * r), 0, -1)
        n, lab, st, _ = cv2.connectedComponentsWithStats(outside, connectivity=8)
        thick_border, thick_free = [], []
        for i in range(1, n):
            part = np.where(lab == i, 255, 0).astype(np.uint8)
            if cv2.distanceTransform(part, cv2.DIST_L2, 5).max() <= FOREARM_THICK * r:
                continue  # тонкий выступ — палец
            if (touches_border(part) or (seeds is not None and np.any((part > 0) & (seeds > 0)))
                    or (V is not None and far_end_dark(part, hand, V, bg_v, c, r))):
                thick_border.append(part)   # уходит за край кадра или в рукав — предплечье
            else:
                thick_free.append(part)
        core = cv2.subtract(hand, outside)
        if touches_border(core) and thick_free and not rescued:
            # центр попал на предплечье у края кадра: кисть — толстый выступ вдали от края
            search = max(thick_free, key=lambda m: int((m > 0).sum()))
            rescued = True
            continue
        removed = np.zeros_like(hand)
        for part in thick_border:
            removed = cv2.bitwise_or(removed, part)
        kept = largest_component(cv2.subtract(hand, removed))
        if kept is None:
            return hand, np.zeros_like(hand), c, r
        region = None
        if search is not None and np.any((search > 0) & (kept > 0)):
            region = np.where((search > 0) & (kept > 0), 255, 0).astype(np.uint8)
        c, r = palm(kept, region)
        return kept, removed, c, r
    return hand, np.zeros_like(hand), c, r


def segment(bgr):
    """Полная сегментация. Возвращает dict или None, если рука не найдена."""
    img = resize_work(bgr)
    skin, thr, wb, wb_bg, angle = skin_mask(img, return_wb=True)
    rg_img, bg_img = chroma(img)
    if angle is not None:  # кожа отличается от фона не по log(R/G), а по проекции на ось angle
        t = np.deg2rad(angle)
        rg_img = np.cos(t) * rg_img + np.sin(t) * bg_img
    V, bg_v = background_brightness(img, skin)
    rest, first, best, face = skin.copy(), None, None, None
    blocked = np.zeros(skin.shape, np.uint8)  # лица, слившиеся с рукой: в руку не возвращаем
    cache = []

    def faces():  # каскады Хаара — самая дорогая часть, ищем лица не больше раза за кадр
        if not cache:
            cache.append(detect_faces(img))
        return cache[0]

    for _ in range(MAX_CANDIDATES):
        cand = select_hand(rest, img, faces, wb_bg)
        if cand is None:
            break
        fm = merged_face(cand, img)
        if fm is not None:  # вырезаем лицо из кожи и выбираем руку заново
            blocked |= fm
            rest[fm > 0] = 0
            cand = select_hand(rest, img, faces, wb_bg)
            if cand is None:
                break
        area = np.count_nonzero(cand)
        if first is None:
            first = area
        else:
            if area < CAND_MIN_FRAC * first:
                break
            if face is None:  # запасной кандидат не должен быть лицом
                face = np.zeros(skin.shape, np.uint8)
                for box in faces():
                    face |= face_rect(skin.shape, box)
            if np.count_nonzero((cand > 0) & (face > 0)) >= FACE_OVERLAP * area:
                rest[cand > 0] = 0
                continue
        ref = refine_hand(cand, img)
        if blocked.any():  # уточнение по цвету не должно снова прирастить лицо
            cut = largest_component(np.where(blocked > 0, 0, ref).astype(np.uint8))
            ref = cut if cut is not None else ref
        hand, removed, c, r = cut_forearm(ref, V, bg_v)
        hand = fill_shadow_holes(hand, img, rg_img)
        res = {"img": img, "skin": skin, "mask": hand, "removed": removed,
               "center": c, "radius": r, "thr": thr, "axis": angle}
        if best is None:
            best = res
        if border_contact(hand) <= BORDER_CUT * r:
            return res
        # кисть обрезана краем кадра — это не рука с жестом (плечо у камеры), пробуем следующую область
        rest[cand > 0] = 0
    return best


def fill_shadow_holes(hand, bgr, rg=None):
    """Заливает дырки маски, которые по цвету — тень на коже, а не фон.

    Между согнутыми пальцами бывают щели в тени, которые не проходят порог кожи; внутри руки
    получаются дырки, а дырка — главный признак «ОК» (кольцо). В кольце «ОК» виден фон, и по
    цветности log(R/G) дырка как фон вокруг руки. Щель в тени — наполовину кожа.
    Положение дырки на шкале «фон (0) — кожа (1)» и решает.
    """
    cnts, hier = cv2.findContours(hand, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    if hier is None or not (hier[0][:, 3] >= 0).any():
        return hand
    if rg is None:
        rg, _ = chroma(bgr)
    core = cv2.erode(hand, _K5) > 0
    ring = (cv2.dilate(hand, np.ones((25, 25), np.uint8)) > 0) & (cv2.dilate(hand, _K5) == 0)
    if not core.any() or not ring.any():
        return hand
    rg_skin, rg_bg = float(np.median(rg[core])), float(np.median(rg[ring]))
    if rg_skin - rg_bg < 0.05:
        return hand
    out = hand.copy()
    for cnt, h in zip(cnts, hier[0]):
        if h[3] < 0:
            continue
        hole = np.zeros_like(hand)
        cv2.drawContours(hole, [cnt], -1, 255, -1)
        hole = (hole > 0) & (hand == 0)
        if hole.any() and (rg[hole].mean() - rg_bg) / (rg_skin - rg_bg) > HOLE_SKIN_T:
            out[hole] = 255
    return out


def border_contact(mask, margin=2):
    """Сколько пикселей маски лежит в полосе шириной margin у края кадра (на одну полосу)."""
    return (np.count_nonzero(mask[:margin]) + np.count_nonzero(mask[-margin:])
            + np.count_nonzero(mask[:, :margin]) + np.count_nonzero(mask[:, -margin:])) / margin


def draw(seg):
    """Картинка для отладки: рука зелёная, предплечье красное, отверстия синие, ладонь — круг."""
    vis = (seg["img"] * 0.4).astype(np.uint8)
    vis[seg["mask"] > 0] = (0, 200, 0)
    vis[seg["removed"] > 0] = (0, 0, 220)
    cnts, hier = cv2.findContours(seg["mask"], cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    if hier is not None:
        for cnt, h in zip(cnts, hier[0]):
            if h[3] >= 0:  # внутренний контур — отверстие
                cv2.drawContours(vis, [cnt], -1, (255, 120, 0), -1)
    c, r = seg["center"], seg["radius"]
    cv2.circle(vis, (int(c[0]), int(c[1])), int(r), (255, 255, 255), 2)
    cv2.circle(vis, (int(c[0]), int(c[1])), int(CUT_R * r), (0, 255, 255), 1)
    return vis
