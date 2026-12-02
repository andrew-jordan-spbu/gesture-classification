#!/usr/bin/env python3
"""Признаки по датасету, оценка классификаторов и обучение итоговой модели.

    python train.py                              # признаки (с кэшем), оценка, сохранение model.joblib
    python train.py --rebuild                    # пересчитать признаки заново
    python train.py --data data/raw "data/raw 2" # обучение на нескольких папках с кадрами

Оценка двумя способами:
  1. Stratified 5-fold (3 повтора) — обычная кросс-валидация. Соседние кадры одной серии
     очень похожи, поэтому эта оценка оптимистична.
  2. «Новый ракурс»: обучаем на трёх комбинациях рука x сторона, тестируем на четвёртой,
     которую модель не видела (например, обучение без левой руки тыльной стороной).
     Это проверка инвариантности признаков к отражению.
  3. «Новый человек» (если в данных больше одного автора — поле в имени файла): обучаем на
     кадрах остальных людей, тестируем на кадрах этого человека. Другая рука, другая комната,
     другая камера и свет — самая честная из трёх оценок.

Обучение идёт на подклассах (варианты «или» и разновидности «другого жеста» — отдельные
классы), а ответ объединяется обратно в 11 классов. Так «другой жест» не превращается
в одно большое размытое облако, которое затягивает соседние классы.
"""
import argparse
import time
import warnings
from pathlib import Path

import cv2
import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

import features as F
import segment as S

CLASS_NAMES = {
    "kamen": "Камень", "bumaga": "Бумага", "nozhnitsy": "Ножницы", "klass": "Класс",
    "ok": "ОК", "koza": "Коза", "pozvoni": "Позвони мне", "pistolet": "Пистолет",
    "tri": "Три пальца", "fiksiki": "Фиксики", "drugoy": "Другой жест",
}
CLASS_ORDER = list(CLASS_NAMES)

# у редких подклассов («другой: средний палец») во внутреннем подборе параметров SVM
# бывает 2 кадра на фолд — sklearn об этом предупреждает, на результат это не влияет
warnings.filterwarnings("ignore", message="The least populated class in y")


META = ["file", "source", "cls", "variant", "hand", "side", "person"]


def build_features(roots, cache: Path, rebuild: bool):
    sources = [str(r) for r in roots]
    files = {(str(root), f.name) for root in roots for f in Path(root).glob("*/*.jpg")}
    missing_file = cache.with_name(cache.stem + "_no_hand.csv")  # кадры, где рука не найдена
    if cache.exists() and not rebuild:
        df = pd.read_csv(cache)
        if "source" in df.columns:
            cached = set(zip(df["source"], df["file"]))
            if missing_file.exists():
                m = pd.read_csv(missing_file)
                cached |= set(zip(m["source"], m["file"]))
            if cached == files:  # те же кадры — берём кэш; добавили или удалили кадры — считаем заново
                return df
        print("Кэш признаков посчитан для других кадров — считаем заново")
    missing = []
    rows, names = [], None
    t0 = time.time()
    for root in roots:
        for f in sorted(Path(root).glob("*/*.jpg")):
            parts = f.stem.split("__")
            cls, var, hand, side = parts[:4]
            person = parts[4] if len(parts) > 5 else "-"
            seg = S.segment(cv2.imread(str(f)))
            if seg is None:
                print(f"  рука не найдена: {f.name}")
                missing.append((str(root), f.name))
                continue
            vec, names = F.extract(seg)
            rows.append([f.name, str(root), cls, var, hand, side, person, *vec])
    df = pd.DataFrame(rows, columns=[*META, *names])
    df.to_csv(cache, index=False)
    pd.DataFrame(missing, columns=["source", "file"]).to_csv(missing_file, index=False)
    print(f"Признаки: {len(df)} кадров x {len(names)} признаков, {time.time() - t0:.1f} с")
    return df


def models():
    svm = GridSearchCV(make_pipeline(StandardScaler(), SVC(kernel="rbf", class_weight="balanced")),
                       {"svc__C": [1, 10, 100], "svc__gamma": ["scale", 0.003, 0.01, 0.03]},
                       cv=3, n_jobs=-1)
    knn = make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=3, weights="distance"))
    rf = RandomForestClassifier(n_estimators=500, class_weight="balanced", random_state=0, n_jobs=-1)
    return {"SVM (RBF)": svm, "kNN (k=3)": knn, "Случайный лес": rf}


def to_class(pred):
    """Подкласс «koza:TIL» -> класс «koza»."""
    return np.array([p.split(":")[0] for p in pred], dtype=object)


def cv_stratified(model, X, y, ysub, repeats=3):
    pred_all, accs, f1s = np.empty((repeats, len(y)), dtype=object), [], []
    for rep in range(repeats):
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=rep)
        for tr, te in skf.split(X, y):
            m = clone(model).fit(X[tr], ysub[tr])
            pred_all[rep, te] = to_class(m.predict(X[te]))
        accs.append(accuracy_score(y, pred_all[rep]))
        f1s.append(f1_score(y, pred_all[rep], average="macro"))
    return np.mean(accs), np.std(accs), np.mean(f1s), pred_all[0]


def cv_leave_group(model, X, y, ysub, group):
    """Обучение на всех группах, кроме одной, тест на ней; так по очереди для каждой группы.

    group — ракурс (рука-сторона) для оценки «новый ракурс» или автор кадров для «новый человек».
    Возвращает точность по всем кадрам, точность по каждой группе и предсказания.
    """
    pred = np.empty(len(y), dtype=object)
    per_group = {}
    for v in np.unique(group):
        te = group == v
        m = clone(model).fit(X[~te], ysub[~te])
        pred[te] = to_class(m.predict(X[te]))
        per_group[v] = accuracy_score(y[te], pred[te])
    return accuracy_score(y, pred), per_group, pred


def save_confusion(y, pred, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    cm = confusion_matrix(y, pred, labels=CLASS_ORDER)
    names = [CLASS_NAMES[c] for c in CLASS_ORDER]
    fig, ax = plt.subplots(figsize=(8, 7))
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(names)), names, rotation=45, ha="right")
    ax.set_yticks(range(len(names)), names)
    ax.set_xlabel("Предсказано")
    ax.set_ylabel("На самом деле")
    for i in range(len(names)):
        for j in range(len(names)):
            if cm[i, j]:
                ax.text(j, i, cm[i, j], ha="center", va="center",
                        color="white" if cm[i, j] > cm.max() / 2 else "black")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", nargs="+", default=["data/raw"], help="папки с кадрами (можно несколько)")
    ap.add_argument("--rebuild", action="store_true")
    ap.add_argument("--out", default="results")
    ap.add_argument("--model", default="model.joblib", help="куда сохранить итоговую модель")
    ap.add_argument("--group-by", choices=["person", "source"], default="person",
                    help="оценка «новый человек»: по полю <человек> в имени файла или по папке с кадрами "
                         "(source — если в именах человек указан неверно, или чтобы проверить «новую съёмку»)")
    ap.add_argument("--skip-groups", action="store_true", help="не считать вклад групп признаков (это самая долгая часть)")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(exist_ok=True)

    df = build_features(args.data, out / "features.csv", args.rebuild)
    feat_cols = [c for c in df.columns if c not in META]
    X = df[feat_cols].to_numpy(float)
    y = df["cls"].to_numpy()
    ysub = np.where(df["variant"] == "-", df["cls"], df["cls"] + ":" + df["variant"]).astype(object)
    view = (df["hand"] + "-" + df["side"]).to_numpy()
    person = df["person" if args.group_by == "person" else "source"].astype(str).to_numpy()
    several = len(np.unique(person)) > 1
    print(f"\nКадров: {len(y)}, признаков: {X.shape[1]}")
    print(pd.crosstab(df["cls"], person).reindex(CLASS_ORDER).to_string(), "\n")

    report = []
    best_name, best_acc, best_score, best_pred, best_pred_p = None, -1, -1, None, None
    for name, model in models().items():
        acc, sd, f1, pred = cv_stratified(model, X, y, ysub)
        acc_v, per_view, _ = cv_leave_group(model, X, y, ysub, view)
        pv = ", ".join(f"{k}: {v:.2f}" for k, v in per_view.items())
        line = (f"{name:15} 5-fold: точность {acc:.3f} ± {sd:.3f}, macro-F1 {f1:.3f} | "
                f"новый ракурс: {acc_v:.3f} ({pv})")
        scores = [acc, acc_v]
        if several:
            acc_p, per_person, pred_p = cv_leave_group(model, X, y, ysub, person)
            pp = ", ".join(f"{k}: {v:.2f}" for k, v in per_person.items())
            f1_p = f1_score(y, pred_p, average="macro")
            line += f" | новый человек: {acc_p:.3f}, macro-F1 {f1_p:.3f} ({pp})"
            scores.append(acc_p)
        print(line)
        report.append(line)
        # итоговую модель выбираем по среднему оценок (5-fold оптимистичен) и только
        # среди моделей с вероятностями: по ним демо считает уверенность и порог «Не уверен»
        score = float(np.mean(scores))
        if hasattr(model, "predict_proba") and score > best_score:
            best_name, best_acc, best_score, best_pred = name, acc, score, pred
            best_pred_p = pred_p if several else None

    save_confusion(y, best_pred, out / "confusion.png")
    print(f"\nЛучшая модель: {best_name}. Матрица ошибок: {out / 'confusion.png'}")
    errs = df.loc[best_pred != y, ["file"]].assign(pred=best_pred[best_pred != y])
    errs.to_csv(out / "errors.csv", index=False)
    print(f"Ошибок: {len(errs)} (список в {out / 'errors.csv'})")
    if best_pred_p is not None:
        save_confusion(y, best_pred_p, out / "confusion_new_person.png")
        errs = df.loc[best_pred_p != y, ["file", "person"]].assign(pred=best_pred_p[best_pred_p != y])
        errs.to_csv(out / "errors_new_person.csv", index=False)
        print(f"«Новый человек»: ошибок {len(errs)}, матрица {out / 'confusion_new_person.png'}")

    # вклад групп признаков: лучшая модель без каждой группы
    if not args.skip_groups:
        print(f"\nВклад групп признаков ({best_name}, 5-fold, без группы; со всеми: {best_acc:.3f}):")
        report.append(f"Вклад групп ({best_name}), со всеми признаками: {best_acc:.3f}")
        groups = sorted({c.split("_")[0].rstrip("0123456789") for c in feat_cols})
        for g in groups:
            keep = [i for i, c in enumerate(feat_cols) if c.split("_")[0].rstrip("0123456789") != g]
            acc, _, _, _ = cv_stratified(models()[best_name], X[:, keep], y, ysub)
            line = f"  без {g:10} -> {acc:.3f}"
            print(line)
            report.append(line)

    final = models()[best_name].fit(X, ysub)
    joblib.dump({"model": final, "features": feat_cols, "classes": CLASS_ORDER,
                 "names": CLASS_NAMES, "model_name": best_name}, args.model)
    (out / "report.txt").write_text("\n".join(report), encoding="utf-8")
    print(f"\nИтоговая модель сохранена: {args.model}")


if __name__ == "__main__":
    main()
