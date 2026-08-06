import unittest
from pathlib import Path


class InternalPretrainCoverageTest(unittest.TestCase):
    @staticmethod
    def _source():
        return Path("managers/internal_pretrain_manager.py").read_text(
            encoding="utf-8"
        )

    def test_full_target_mlm_stream_is_the_epoch_clock(self):
        source = self._source()
        self.assertIn("for step, mlm_batch in enumerate", source)
        self.assertIn("tqdm(mlm_dataloader", source)
        self.assertIn("labeled_iter = iter(data.train_labeled_dataloader)", source)
        self.assertIn("labeled_batch = next(labeled_iter)", source)
        self.assertIn("(step + 1) == len(mlm_dataloader)", source)

    def test_optimizer_horizon_uses_full_target_loader(self):
        source = self._source()
        self.assertIn("len(data.train_semi_pretrain_dataloader)", source)
        self.assertNotIn("len(data.train_labeled_dataloader) / grad_accum_steps", source)

    def test_replayed_ce_is_normalized_to_one_labeled_pass(self):
        source = self._source()
        self.assertIn("ce_replay_weight = min(", source)
        self.assertIn("len(data.train_labeled_dataloader)", source)
        self.assertIn("lossTOT = ce_replay_weight * loss_src + loss_mlm", source)
        self.assertIn("args.internal_pretrain_patience", source)


if __name__ == "__main__":
    unittest.main()
