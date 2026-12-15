import unittest
from kaggle_worker import AdaptiveMemoryFilter


class MemoryTests(unittest.TestCase):
    def select(self, scores):
        return AdaptiveMemoryFilter.select(scores, [[1.] * len(scores) for _ in scores])

    def test_budget(self):
        for score, expected in [((.95,.95,1),2), ((.86,.6,1),3), ((.72,.4,1),4)]:
            self.assertEqual(self.select([score]*6), list(range(expected)))

    def test_occlusion(self):
        self.assertEqual(self.select([(.1,.2,.1)] + [(.95,.9,1)]*5), [1,2,3,4,5])

    def test_keep_available(self):
        self.assertEqual(self.select([(.2,.2,.2)]), [0])

    def test_diversity(self):
        self.assertEqual(AdaptiveMemoryFilter.select([(.95,.95,1)]*3,
                         [[1,1,0],[1,1,0],[0,0,1]]), [0,2])

    def test_conditioning_only(self):
        entries = [(0, {}), (1, None)]
        self.assertEqual(AdaptiveMemoryFilter()(entries), entries)

    def test_tensor_filter(self):
        try:
            import torch
        except ImportError:
            self.skipTest("requires PyTorch")
        entries = [(0, {})]
        for pos in range(1, 7):
            features = torch.ones(1, 4, 8, 8, dtype=torch.bfloat16)
            if pos == 2:
                features[:, :, :4] = -1
            entries.append((pos, dict(maskmem_features=features, best_iou_score=torch.tensor([.95]),
                                      kf_score=torch.tensor([.95]), object_score_logits=torch.tensor([[8.]]))))
        prune = AdaptiveMemoryFilter()
        self.assertEqual([pos for pos, _ in prune(entries)], [0, 2, 6])
        self.assertEqual((prune.retained, prune.candidates), (2, 6))
        self.assertEqual(prune.histogram, {2: 1})
        self.assertEqual([pos for pos, _ in prune(entries)], [0, 2, 6])
