import unittest

import torch
from torch.utils.data import DataLoader, TensorDataset

from model import ConditionalVAE, vae_loss
from train import build_parser, evaluate_loader, uses_unsupported_objective


class LossTest(unittest.TestCase):
    def test_loss_is_reconstruction_plus_weighted_kl(self):
        images = torch.zeros(3, 1, 2, 2)
        logits = torch.zeros_like(images, requires_grad=True)
        mu = torch.ones(3, 2, requires_grad=True)
        logvar = torch.zeros(3, 2, requires_grad=True)

        losses = vae_loss(logits, images, mu, logvar, beta=2.5)

        self.assertEqual(set(losses), {"loss", "reconstruction", "kl"})
        self.assertTrue(torch.allclose(
            losses["loss"], losses["reconstruction"] + 2.5 * losses["kl"],
        ))
        losses["loss"].backward()
        self.assertIsNotNone(logits.grad)
        self.assertIsNotNone(mu.grad)
        self.assertIsNotNone(logvar.grad)

    def test_standard_normal_posterior_has_zero_kl(self):
        images = torch.zeros(2, 1, 2, 2)
        losses = vae_loss(
            torch.zeros_like(images), images,
            torch.zeros(2, 3), torch.zeros(2, 3),
        )
        self.assertEqual(losses["kl"].item(), 0.0)


class ModelTest(unittest.TestCase):
    def test_shapes_and_reparameterization_gradient(self):
        model = ConditionalVAE(latent_dim=3)
        images = torch.zeros(4, 1, 28, 28)
        labels = torch.tensor([0, 1, 2, 3])

        logits, mu, logvar = model(images, labels)

        self.assertEqual(logits.shape, images.shape)
        self.assertEqual(mu.shape, (4, 3))
        self.assertEqual(logvar.shape, (4, 3))
        vae_loss(logits, images, mu, logvar)["loss"].backward()
        self.assertIsNotNone(model.mu_head.weight.grad)
        self.assertIsNotNone(model.logvar_head.weight.grad)

    def test_mean_reconstruction_is_deterministic(self):
        model = ConditionalVAE(latent_dim=3)
        images = torch.zeros(2, 1, 28, 28)
        labels = torch.tensor([0, 1])
        first, _, _ = model(images, labels, sample=False)
        second, _, _ = model(images, labels, sample=False)
        self.assertTrue(torch.equal(first, second))


class TrainingInterfaceTest(unittest.TestCase):
    def test_cli_exposes_only_kl_training_parameters(self):
        option_strings = {
            option
            for action in build_parser()._actions
            for option in action.option_strings
        }
        self.assertNotIn("--regularizer", option_strings)
        self.assertIn("--beta", option_strings)

    def test_old_kl_checkpoint_is_supported(self):
        self.assertFalse(uses_unsupported_objective({"config": {}}))
        self.assertFalse(uses_unsupported_objective({
            "config": {"regularizer": "kl"},
        }))
        self.assertTrue(uses_unsupported_objective({
            "config": {"regularizer": "removed-objective"},
        }))

    def test_fixed_seed_evaluation_is_reproducible(self):
        torch.manual_seed(3)
        model = ConditionalVAE(latent_dim=3)
        dataset = TensorDataset(
            torch.rand(5, 1, 28, 28), torch.arange(5) % 10,
        )
        loader = DataLoader(dataset, batch_size=4)

        first = evaluate_loader(model, loader, torch.device("cpu"), seed=77)
        second = evaluate_loader(model, loader, torch.device("cpu"), seed=77)

        self.assertEqual(first, second)


if __name__ == "__main__":
    unittest.main()
