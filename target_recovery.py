"""Appearance-based recovery for a single prompted target."""
import math

import cv2
import numpy as np


def _integer_box(box, width, height):
    x1, y1, x2, y2 = np.round(box).astype(int)
    return (int(np.clip(x1, 0, width-1)), int(np.clip(y1, 0, height-1)),
            int(np.clip(x2, 1, width)), int(np.clip(y2, 1, height)))


class TargetAppearance:
    """Search for the prompted object without loading another model."""

    def __init__(self, image, box):
        x1, y1, x2, y2 = _integer_box(box, image.shape[1], image.shape[0])
        self.width, self.height = x2-x1, y2-y1
        self.scale = min(1., 48/max(1, self.height), 1600/max(image.shape[:2]))
        crop = image[y1:y2, x1:x2]
        self.templates = []
        if self.width >= 8 and self.height >= 8 and crop.std(axis=(0, 1)).mean() > 8:
            for factor in (.8, 1., 1.2):
                size = (max(6, round(self.width*self.scale*factor)),
                        max(6, round(self.height*self.scale*factor)))
                template = cv2.resize(crop, size, interpolation=cv2.INTER_LINEAR)
                self.templates.append((template, size))

    def agrees(self, image, box, threshold=.56):
        x, y, width, height = box
        if not (width and height):
            return False
        if not (.35*self.width <= width <= 3*self.width and
                .40*self.height <= height <= 2.5*self.height):
            return False
        # Search only near the current outline to allow for a loose predicted box.
        margin_x, margin_y = self.width//2, self.height//3
        img_height, img_width = image.shape[:2]
        left, top = max(0, x-margin_x), max(0, y-margin_y)
        region = image[top:min(img_height, y+height+margin_y),
                       left:min(img_width, x+width+margin_x)]
        matched, score = self.search(region)
        if matched is None or score < threshold:
            return False
        matched += [left, top, left, top]
        dx = (matched[0]+matched[2])/2 - (x+width/2)
        dy = (matched[1]+matched[3])/2 - (y+height/2)
        return abs(dx) <= max(width, self.width)*.5 and abs(dy) <= max(height, self.height)*.5

    def search(self, image, center=None):
        if not self.templates:
            return None, 0.
        origin_x = origin_y = 0
        if center is not None:
            radius = 4 * max(self.width, self.height)
            x, y = map(int, center)
            origin_x, origin_y = max(0, x-radius), max(0, y-radius)
            image = image[origin_y:y+radius, origin_x:x+radius]
        if self.scale != 1:
            image = cv2.resize(image, None, fx=self.scale, fy=self.scale,
                               interpolation=cv2.INTER_LINEAR)
        best_box, best_score = None, 0.
        for template, (width, height) in self.templates:
            if image.shape[0] < height or image.shape[1] < width:
                continue
            response = cv2.matchTemplate(image, template, cv2.TM_CCOEFF_NORMED)
            _, score, _, (x, y) = cv2.minMaxLoc(response)
            if score > best_score:
                best_score = score
                best_box = (np.array([x, y, x+width, y+height], dtype=np.float32) / self.scale
                            + np.array([origin_x, origin_y, origin_x, origin_y], dtype=np.float32))
        return best_box, best_score


class FrameTail:
    """Renumber the unprocessed part of a video without copying its frame cache."""

    def __init__(self, frames, offset):
        self.frames = frames
        self.offset = offset

    def __len__(self):
        return len(self.frames) - self.offset

    def __getitem__(self, index):
        return self.frames[self.offset+index]


def propagate_with_recovery(predictor, state, first_box, read_frame, events, *, frame_rate=6):
    """Re-prompt on two agreeing sightings after the output becomes unreliable."""
    appearance = TargetAppearance(read_frame(0), first_box)
    total = state["num_frames"]
    images = state["images"]
    restart_at = 0
    misses = 0
    pending = None
    last_seen = (np.asarray(first_box[:2]) + first_box[2:]) / 2
    visible_pixels = (appearance.width * appearance.height * predictor.image_size**2 /
                      (state["video_width"] * state["video_height"]))
    well_resolved = visible_pixels >= 20**2
    # A short partial blockage can clear on its own. Avoid replacing good history
    # until the appearance has been unreliable for roughly a second.
    required_misses = max(2, math.ceil(1.15 * frame_rate))
    probe_interval = max(2, round(frame_rate / 6))
    stream = predictor.propagate_in_video(state)
    for index in range(total):
        local_index, objects, logits = next(stream)
        assert local_index == index - restart_at
        mask = logits[0, 0].gt(0).cpu().numpy()
        if index and well_resolved and index % max(12, round(frame_rate * 2)):
            current = state["output_dict"]["non_cond_frame_outputs"].get(local_index, {})
            quality = current.get("best_iou_score")
            presence = current.get("object_score_logits")
            if (quality is not None and presence is not None
                    and quality.item() >= .55 and presence.item() > 0):
                x, y, width, height = cv2.boundingRect(mask.view(np.uint8))
                center = np.array([x+width/2, y+height/2])
                area_ratio = width * height / (appearance.width * appearance.height)
                if .25 <= area_ratio <= 4 and np.linalg.norm(center-last_seen) < appearance.height:
                    last_seen = center
                    misses = 0
                    pending = None
                    yield index, objects, mask
                    continue
        # While the target is lost, space out full searches. Confirm a possible
        # sighting on the very next frame instead of waiting for another probe.
        if misses >= 2 and pending is None and (misses+1) % probe_interval:
            misses += 1
        elif index and appearance.templates and (misses or index % 2 == 0):
            frame = read_frame(index)
            predicted = cv2.boundingRect(mask.view(np.uint8))
            if appearance.agrees(frame, predicted, threshold=.62 if misses >= 2 else .56):
                misses = 0
                pending = None
                x, y, w, h = predicted
                last_seen = (x+w/2, y+h/2)
            else:
                misses += 1
            if misses >= 2:
                # Start near the most recent reliable position. Occasionally search the
                # full image if the object has been gone for a longer stretch.
                found, score = appearance.search(frame, None if misses % 12 == 0 else last_seen)
                if found is None or score < .60:
                    pending = None
                else:
                    center = (found[:2] + found[2:]) / 2
                    agrees = pending is not None and np.linalg.norm(center-pending) <= appearance.height
                    pending = center
                    # A weaker first sighting can start a candidate. A stronger
                    # repeat is needed before replacing a live tracking state.
                    if agrees and score >= .65 and misses >= required_misses:
                        stream.close()
                        cached = state["cached_features"].get(local_index)
                        predictor.reset_state(state)
                        state["images"] = FrameTail(images, index)
                        state["num_frames"] = total-index
                        state["cached_features"] = {0: cached} if cached is not None else {}
                        predictor.kf_mean = predictor.kf_covariance = None
                        predictor.stable_frames = 0
                        predictor.add_new_points_or_box(state, frame_idx=0, obj_id=1, box=found)
                        stream = predictor.propagate_in_video(state)
                        _, objects, logits = next(stream)
                        mask = logits[0, 0].gt(0).cpu().numpy()
                        restart_at = index
                        events.append({"index": index, "appearance_score": float(score),
                                       "unreliable_frames": misses})
                        misses = 0
                        last_seen = center
                        pending = None
        yield index, objects, mask
