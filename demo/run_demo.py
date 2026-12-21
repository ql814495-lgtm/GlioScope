# -*- coding: utf-8 -*-
"""
run_demo.py
Test data for GlioScope-O. Applies the five trained omics models (one per cross-validation round) to the
246 patients of the TCGA hold-out cohort and prints the patient-level accuracy.

Input (in demo/data and demo/weights)
  holdout_patients.csv            patient identifier and WHO 2021 class of the 246 hold-out patients
  holdout_features_round{k}.npz   standardized matrix of the 1,350 omics features selected in round k
                                  (expression, methylation, mutation, copy number; a missing data type is 0)
  round{k}/vae_model.pth          masked variational autoencoder of round k
  round{k}/best_cascade.pth       cascade heads of round k

Run from the repository root:
  python demo/run_demo.py
Output: demo/demo_predictions.csv and the accuracy on the screen (expected values in demo/expected_output.txt).
Runs on a CPU in a few seconds.
"""
import os
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

HERE = os.path.dirname(os.path.abspath(__file__))
SIX = ["Astro_G2", "Astro_G3", "Astro_G4", "GBM_G4", "Oligo_G2", "Oligo_G3"]
SUB = np.array([0, 0, 0, 1, 2, 2])                       # subtype of each of the six classes
HIER = {0: (0, 0), 1: (0, 1), 2: (0, 2), 3: (2, 0), 4: (1, 0), 5: (1, 1)}
LATENT = 128


class UnsupervisedVAE(nn.Module):
    def __init__(self, input_dim, latent_dim):
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(input_dim, 512), nn.BatchNorm1d(512), nn.ReLU(),
                                     nn.Linear(512, 256), nn.BatchNorm1d(256), nn.ReLU())
        self.fc_mu = nn.Linear(256, latent_dim)
        self.fc_logvar = nn.Linear(256, latent_dim)
        self.decoder = nn.Sequential(nn.Linear(latent_dim, 256), nn.ReLU(), nn.Linear(256, 512), nn.ReLU(),
                                     nn.Linear(512, input_dim))

    def forward(self, x):
        return self.fc_mu(self.encoder(x))


class BranchNet(nn.Module):
    def __init__(self, in_dim, out_dim):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(in_dim, 32), nn.ReLU(), nn.Dropout(0.2), nn.Linear(32, out_dim))

    def forward(self, x):
        return self.net(x)


class UnifiedCascadeModel(nn.Module):
    """Subtype head and one grade head per subtype; the six-class probability is their product."""
    def __init__(self):
        super().__init__()
        self.sub_net, self.ast_net, self.oli_net = BranchNet(LATENT, 3), BranchNet(LATENT, 3), BranchNet(LATENT, 2)

    def forward(self, x):
        sp, ap, op = (torch.softmax(n(x), 1) for n in (self.sub_net, self.ast_net, self.oli_net))
        cols = []
        for i in range(6):
            s, g = HIER[i]
            cols.append(sp[:, 0] * ap[:, g] if s == 0 else (sp[:, 1] * op[:, g] if s == 1 else sp[:, 2]))
        return torch.stack(cols, 1)


def main():
    pats = pd.read_csv(os.path.join(HERE, "data", "holdout_patients.csv")).set_index("patient_id")
    y = pats.WHO2021_class.map(SIX.index).values
    probs = []
    for k in range(5):
        z = np.load(os.path.join(HERE, "data", f"holdout_features_round{k}.npz"))
        X = torch.tensor(z["X"], dtype=torch.float32)
        vae = UnsupervisedVAE(X.shape[1], LATENT)
        vae.load_state_dict(torch.load(os.path.join(HERE, "weights", f"round{k}", "vae_model.pth"), map_location="cpu")); vae.eval()
        cas = UnifiedCascadeModel()
        cas.load_state_dict(torch.load(os.path.join(HERE, "weights", f"round{k}", "best_cascade.pth"), map_location="cpu")); cas.eval()
        with torch.no_grad():
            probs.append(cas(vae(X)).numpy())
    P = np.mean(probs, 0); pred = P.argmax(1); st = SUB[y]
    out = pd.DataFrame(P, index=pats.index, columns=["p_" + c for c in SIX])
    out.insert(0, "true_class", pats.WHO2021_class); out.insert(1, "predicted_class", [SIX[i] for i in pred])
    out.to_csv(os.path.join(HERE, "demo_predictions.csv"))
    ag, og = st == 0, st == 2
    print(f"patients                        {len(y)}")
    print(f"six-class accuracy              {(pred == y).mean():.3f}")
    print(f"subtype accuracy                {(SUB[pred] == st).mean():.3f}")
    print(f"grade accuracy, astrocytoma     {(P[ag][:, :3].argmax(1) == y[ag]).mean():.3f}  (n = {ag.sum()})")
    print(f"grade accuracy, oligodendroglioma {(P[og][:, 4:].argmax(1) + 4 == y[og]).mean():.3f}  (n = {og.sum()})")
    print("predictions written to demo/demo_predictions.csv")


if __name__ == "__main__":
    main()
