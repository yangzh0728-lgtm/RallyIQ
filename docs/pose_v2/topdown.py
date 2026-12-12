"""Top-down RTMPose / RTMW (SimCC) ONNX runner, following the rtmlib / mmdeploy reference
preprocessing (Apache-2.0): bbox padded x1.25, aspect fixed to the model input, affine warp,
RGB, mean/std normalisation; SimCC argmax decode with split ratio 2."""
import numpy as np, cv2, onnxruntime as ort, os

MEAN = np.array([123.675, 116.28, 103.53], np.float32)
STD = np.array([58.395, 57.12, 57.375], np.float32)


def _affine(center, scale, out_wh):
    w, h = out_wh
    src_w = scale[0]
    src = np.array([center, center + [0, src_w * -0.5], [0, 0]], np.float32)
    dst = np.array([[w * 0.5, h * 0.5], [w * 0.5, h * 0.5 - w * 0.5], [0, 0]], np.float32)
    src[2] = src[1] + [-(src[0] - src[1])[1], (src[0] - src[1])[0]]
    dst[2] = dst[1] + [-(dst[0] - dst[1])[1], (dst[0] - dst[1])[0]]
    return cv2.getAffineTransform(src, dst)


H26_FLIP = [0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15, 17, 18, 19, 21, 20, 23, 22, 25, 24]


class TopDown:
    def __init__(self, path, threads=2, provider='cpu', padding=1.25, flip=False):
        if os.path.isdir(path):
            path = os.path.join(path, 'end2end.onnx')
        so = ort.SessionOptions(); so.intra_op_num_threads = threads; so.inter_op_num_threads = 1
        so.log_severity_level = 3
        if provider.startswith('coreml'):
            units = {'coreml': 'ALL', 'coreml-gpu': 'CPUAndGPU', 'coreml-ane': 'CPUAndNeuralEngine'}[provider]
            prov = [('CoreMLExecutionProvider', {'ModelFormat': 'MLProgram', 'MLComputeUnits': units,
                     'ModelCacheDirectory': os.path.expanduser('~/.cache/rallyiq/coreml_pose_v1')}), 'CPUExecutionProvider']
            os.makedirs(os.path.expanduser('~/.cache/rallyiq/coreml_pose_v1'), exist_ok=True)
        else:
            prov = ['CPUExecutionProvider']
        self.s = ort.InferenceSession(path, so, providers=prov)
        shp = self.s.get_inputs()[0].shape  # 1,3,H,W
        self.h, self.w = int(shp[2]), int(shp[3])
        self.padding = padding
        self.flip = flip

    def prep(self, img, bbox):
        x1, y1, x2, y2 = map(float, bbox[:4])
        c = np.array([(x1 + x2) / 2, (y1 + y2) / 2], np.float32)
        s = np.array([x2 - x1, y2 - y1], np.float32) * self.padding
        ar = self.w / self.h
        if s[0] > s[1] * ar: s[1] = s[0] / ar
        else: s[0] = s[1] * ar
        M = _affine(c, s, (self.w, self.h))
        crop = cv2.warpAffine(img, M, (self.w, self.h), flags=cv2.INTER_LINEAR)
        x = (crop[:, :, ::-1].astype(np.float32) - MEAN) / STD
        return x.transpose(2, 0, 1)[None], c, s

    def __call__(self, img, bboxes):
        out = []
        for b in bboxes:
            x, c, s = self.prep(img, b)
            sx, sy = self.s.run(None, {self.s.get_inputs()[0].name: x})
            sx, sy = sx[0], sy[0]
            if self.flip:  # pose-v2 P3: horizontal-flip test-time augmentation (halpe26), average SimCC vectors
                fx, fy = self.s.run(None, {self.s.get_inputs()[0].name: np.ascontiguousarray(x[..., ::-1])})
                fx, fy = fx[0][H26_FLIP, ::-1], fy[0][H26_FLIP]
                # SimCC x bins: index i of the flipped image maps to (2W-1-i); reversing the bin axis does that
                sx, sy = 0.5 * (sx + fx), 0.5 * (sy + fy)
            ix, iy = sx.argmax(-1), sy.argmax(-1)
            vx, vy = sx.max(-1), sy.max(-1)
            kx, ky = ix / 2.0, iy / 2.0
            v = 0.5 * (vx + vy)
            px = kx / self.w * s[0] + c[0] - s[0] / 2
            py = ky / self.h * s[1] + c[1] - s[1] / 2
            out.append(np.stack([px, py, v], -1))
        return out
