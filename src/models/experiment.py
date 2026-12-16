"""Train candidates, select and calibrate on validation, then evaluate held-out photos."""
import json
import shutil
import subprocess
import sys

import numpy as np

from src import config
from src.data import dataset
from src.models.evaluate import run


def baseline_entry(results_dir):
    """Baseline metrics in the same shape run() returns: {'test': metrics, '_field': metrics}."""
    baseline = json.loads((results_dir / 'baseline_metrics.json').read_text())
    field = json.loads((results_dir / 'baseline_field_metrics.json').read_text())
    return {'test': baseline['colour_hist_random_forest']['test'], '_field': field}


def gradcam_figure(n_per_row=3):
    """Grad-CAM grid on FIELD photos: top row correct, bottom row wrong predictions, each from a different class (representative,
    not just the first class in folder order). Run alone with: python -c "from src.models.experiment import gradcam_figure; gradcam_figure()"."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from src.models.predictor import KerasPredictor
    from src.data.prepare import load_image
    from app.logic import overlay_heatmap

    names = sorted(config.CLASSES)
    predictor = KerasPredictor(config.MODELS_DIR / 'best.keras')
    paths, labels = dataset.list_field(names)
    by_class = {}
    for path, label in zip(paths, labels):
        by_class.setdefault(int(label), []).append(path)
    picks = {True: [], False: []}
    for label in np.random.default_rng(config.SEED).permutation(sorted(by_class)):
        for path in by_class[label][:15]:
            img = load_image(path)
            pred = predictor.predict(img)[0]
            ok = pred.class_name == names[label]
            if len(picks[ok]) < n_per_row and not any(names[label] == t for t, *_ in picks[ok]):
                picks[ok].append((names[label], pred.class_name, pred.confidence, img))
                break
        if all(len(v) == n_per_row for v in picks.values()):
            break
    fig, axes = plt.subplots(2, n_per_row, figsize=(4 * n_per_row, 7.6))
    for row, ok in enumerate((True, False)):
        for col in range(n_per_row):
            ax = axes[row, col]
            ax.axis('off')
            if col < len(picks[ok]):
                true, pred, conf, img = picks[ok][col]
                ax.imshow(overlay_heatmap(img, predictor.gradcam(img)))
                ax.set_title(f"true: {true}\npred: {pred} ({conf:.0%})", fontsize=8, color='black' if ok else 'darkred')
    fig.suptitle('Grad-CAM on field photos - top: correct, bottom: wrong', fontsize=11)
    fig.tight_layout()
    fig.savefig(config.RESULTS_DIR / 'field_gradcam.png', dpi=110)


def main():
    import argparse
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--small-epochs', type=int, default=25)
    ap.add_argument('--mobile-epochs', type=int, default=10)
    ap.add_argument('--finetune-epochs', type=int, default=10)
    a = ap.parse_args()
    import tensorflow as tf
    from sklearn.metrics import f1_score
    import matplotlib.pyplot as plt

    names = sorted(config.CLASSES)
    for split in ('train', 'val', 'test'):
        _, labels = dataset.list_split(config.PROCESSED_DIR, split, names)
        if len(set(labels)) != len(names):
            raise ValueError(f'Prepare all 13 classes in {split} before training.')
    field_paths, field_labels = dataset.list_field(names)
    if len(set(field_labels)) != len(names):
        raise ValueError('Build the complete field set before starting.')
    paths, labels = dataset.list_split(config.PROCESSED_DIR, 'val', names)
    validation = dataset.make_tf_dataset_from_paths(paths, labels)
    scores = {}
    outputs = {}
    for name, architecture, extra in [
        ('small_cnn', 'small', []), ('small_unweighted', 'small', ['--unweighted']),
        ('mobile_head', 'mobilenet', []),
        ('mobile_tuned', 'mobilenet', ['--finetune-epochs', str(a.finetune_epochs)])
    ]:
        subprocess.run([sys.executable, '-m', 'src.models.train', '--model', architecture,
                        '--name', name, '--epochs', str(a.small_epochs if architecture == 'small' else a.mobile_epochs),
                        *extra], check=True)
        model = tf.keras.models.load_model(config.MODELS_DIR / f'{name}.keras')
        outputs[name] = model.predict(validation, verbose=0)
        scores[name] = float(f1_score(labels, outputs[name].argmax(1), average='macro'))
        tf.keras.backend.clear_session()
    winner = max(scores, key=scores.get)
    probabilities = outputs[winner]
    confidence = probabilities.max(1)
    correct = probabilities.argmax(1) == labels
    rows = []
    for percent in range(30, 96):
        accepted = confidence >= percent / 100
        if accepted.any():
            rows.append(dict(threshold=percent / 100, coverage=float(accepted.mean()),
                             accuracy=float(correct[accepted].mean())))
    threshold = next((r['threshold'] for r in rows if r['accuracy'] >= config.THRESHOLD_TARGET_ACC), 1.01)
    summary = dict(winner=winner, validation_macro_f1=scores, threshold=threshold, sweep=rows)
    (config.RESULTS_DIR / 'selection.json').write_text(json.dumps(summary, indent=2))
    shutil.copyfile(config.MODELS_DIR / f'{winner}.keras', config.MODELS_DIR / 'best.keras')
    results = {name: run(config.MODELS_DIR / f'{name}.keras', name) for name in scores}
    fig, ax = plt.subplots(figsize=(8, 5))
    results['baseline'] = baseline_entry(config.RESULTS_DIR)
    x = np.arange(len(results))
    for tag, shift in [('test', -.2), ('_field', .2)]:
        ax.bar(x + shift, [r[tag]['accuracy'] for r in results.values()], .4, label=tag.strip('_'))
    ax.set_xticks(x, results.keys(), rotation=15)
    ax.set_ylabel('Accuracy')
    ax.legend()
    fig.tight_layout()
    fig.savefig(config.RESULTS_DIR / 'comparison.png')
    gradcam_figure()


if __name__ == '__main__':
    main()
