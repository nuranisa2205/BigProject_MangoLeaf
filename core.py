"""Logika inti aplikasi: preprocessing (sama persis dengan saat pelatihan),
prediksi, dan Grad-CAM. Dipisah dari app.py agar mudah diuji."""
import json
import os

import cv2
import numpy as np
import tensorflow as tf
from PIL import Image, ImageOps

from seg_utils import leaf_mask, segment_leaf

BASE = os.path.dirname(os.path.abspath(__file__))
IMG = 224
PREPROCESS = {
    'MobileNetV2': tf.keras.applications.mobilenet_v2.preprocess_input,
    'ResNet50': tf.keras.applications.resnet50.preprocess_input,
}


def load_config():
    with open(os.path.join(BASE, 'best_config.json')) as f:
        return json.load(f)


def load_models(cfg):
    model = tf.keras.models.load_model(os.path.join(BASE, 'best_model.keras'), compile=False)
    grad_model = tf.keras.models.Model(
        model.input, [model.get_layer(cfg['last_conv']).output, model.output])
    return model, grad_model


def read_image(file_like):
    """Baca foto (upload/kamera) -> array RGB uint8. Koreksi rotasi EXIF dan
    perkecil foto besar agar skalanya mendekati data latih (~320 px)."""
    pil = Image.open(file_like)
    pil = ImageOps.exif_transpose(pil).convert('RGB')
    pil.thumbnail((400, 400), Image.LANCZOS)
    return np.array(pil)


def prepare(rgb, scenario):
    """Citra RGB uint8 -> array float32 224x224x3 (rentang 0-255),
    diproses sama seperti pipeline pelatihan untuk skenario terpilih."""
    if scenario == 'C':
        bgr = cv2.resize(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), (IMG, IMG))
        bgr = segment_leaf(bgr)
        ok, enc = cv2.imencode('.jpg', bgr)          # meniru simpan JPG saat pelatihan
        bgr = cv2.imdecode(enc, cv2.IMREAD_COLOR)
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype('float32')
    return tf.image.resize(rgb, (IMG, IMG)).numpy().astype('float32')


def leaf_found(rgb, min_ratio=0.08):
    """True jika ada area daun yang cukup besar pada foto."""
    bgr = cv2.resize(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), (IMG, IMG))
    m = leaf_mask(bgr)
    return m is not None and (m > 0).mean() >= min_ratio


def diagnose(grad_model, arch, x):
    """x: float32 (224,224,3) rentang 0-255. Return (probs, indeks_kelas, heatmap 0-1)."""
    xin = tf.convert_to_tensor(PREPROCESS[arch](x[None].copy()))
    with tf.GradientTape() as tape:
        conv_out, preds = grad_model(xin)
        idx = tf.argmax(preds[0])
        score = tf.gather(preds[0], idx)
    grads = tape.gradient(score, conv_out)
    w = tf.reduce_mean(grads, axis=(0, 1, 2))
    heat = tf.squeeze(conv_out[0] @ w[..., tf.newaxis])
    heat = tf.maximum(heat, 0) / (tf.reduce_max(heat) + 1e-8)
    return preds.numpy()[0], int(idx), heat.numpy()


def overlay(img_u8, heat, alpha=0.4):
    hm = cv2.resize(heat, (img_u8.shape[1], img_u8.shape[0]))
    hm = cv2.applyColorMap(np.uint8(255 * hm), cv2.COLORMAP_JET)
    hm = cv2.cvtColor(hm, cv2.COLOR_BGR2RGB)
    return np.uint8((1 - alpha) * img_u8 + alpha * hm)


def pipeline_steps(rgb):
    """Tahapan pengolahan citra untuk ditampilkan (resize, HSV, mask, hasil segmentasi, histogram)."""
    bgr = cv2.resize(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), (IMG, IMG))
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    mask = leaf_mask(bgr)
    seg = segment_leaf(bgr)
    hist = {c: cv2.calcHist([bgr], [i], None, [256], [0, 256]).ravel()
            for i, c in enumerate(['Biru', 'Hijau', 'Merah'])}
    return {
        'resized': cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB),
        'H': (hsv[..., 0].astype(np.float32) * 255 / 179).astype(np.uint8), 'S': hsv[..., 1], 'V': hsv[..., 2],
        'mask': mask if mask is not None else np.zeros((IMG, IMG), np.uint8),
        'segmented': cv2.cvtColor(seg, cv2.COLOR_BGR2RGB),
        'hist': hist,
    }
