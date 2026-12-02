# CIFAR-10 Neural Network Classification

I started this project with a plain linear model on CIFAR-10 and slowly worked my way up to a CNN, trying out different architectures, data augmentations, optimizers and learning rate schedulers along the way.

Once I had a model that classified clean images well, I wanted to know how easily it could be fooled. That led me to FGSM and PGD attacks, and then to FGSM and PGD adversarial training to make the model more robust. I also tested the models against stronger attacks (APGD, FAB, Square and AutoAttack) to see whether my PGD results could be trusted.

After that, I wanted to see if changing how PGD is initialized during adversarial training would make any difference. I tested two ideas in a separate notebook, [HypothesisTesting.ipynb](HypothesisTesting.ipynb).

The main aim was not just to get a good accuracy, but to understand how these models behave and what actually makes them more robust.

## Results at a glance

| Experiment | Test Accuracy |
|---|---:|
| Final clean CNN | 91.89% |
| Clean CNN under FGSM (8/255) | 8.39% |
| Clean CNN under PGD-10 (8/255) | 0.00% |
| FGSM-trained CNN under PGD-10 (8/255) | 20.69% |
| PGD-10-trained CNN under PGD-10 (8/255) | 40.58% |
| PGD-10-trained CNN under AutoAttack (torchattacks, see Section 9) | 36.72% |

PGD adversarial training took the model from 0% to 40.58% under the PGD attack I tested, at the cost of some clean accuracy (91.89% down to 81.85%). Under the AutoAttack I could run on my hardware it kept 36.72%.

Note: these are results from my own experiments, not a worst-case robustness guarantee. My PGD evaluation uses random initialization with a single run and no random restarts. Several of the stronger attacks in Section 9 were also run with reduced iterations or queries. The results have not been averaged over multiple training seeds.

## A note on hardware and reproducibility

All the results, especially the training times, are based on my own hardware (listed at the end). Timings will be different on different hardware. This could also change which models turn out best, because I picked my final models using the timings I got on my machine.

I have tried to make the program as reproducible as possible, but with so much randomness involved (augmentations, random initialization, PGD, and so on), the numbers you get might not match mine exactly. Small differences, like the one between PGD-10 and PGD-15 training, might also change between runs.

## 1. The Dataset

CIFAR-10 has 60,000 colour images of size 32 × 32 across 10 classes (6,000 per class): 50,000 for training and 10,000 for testing. I loaded it with torchvision.datasets and plotted a few images with Matplotlib before building anything.

## 2. Starting Simple

### 2.1 Linear model

My baseline was a model with only linear layers and no activation functions. The accuracy was low, which makes sense: a stack of linear layers is still just one affine transformation, and it can't pick up the non-linear patterns in images.

### 2.2 Adding non-linearity

I added activation functions and raised the epochs from 3 to 10. Accuracy improved noticeably.

### 2.3 First CNN

Since the fully connected models were still not good enough, I moved to convolutional layers. I tried different numbers of conv layers and hidden units, and the CNN was a big jump over the earlier models.

It also overfit: training accuracy was well above testing accuracy. The confusion matrix showed where it struggled, mostly between visually similar classes like cats and dogs, and automobiles and trucks.

| Model | Training Accuracy | Testing Accuracy |
|---|---:|---:|
| Linear Model | 39.46% | 36.88% |
| Linear + Non-Linear | 48.30% | 45.85% |
| Initial CNN | 81.00% | 73.40% |

These are from the early architecture experiments, before any of the improvements below.

## 3. Fighting Overfitting

The initial CNN had a 7.6 point gap between training and testing accuracy (81.00% vs 73.40%), so my next goal was to close it. I added Batch Normalization and Dropout, and then spent a good amount of time on data augmentation, which shows the model different versions of the same image.

- RandomHorizontalFlip + RandomCrop (with padding so the image size stays the same) gave a big improvement straight away. ColorJitter didn't do as well as this pair.
- TrivialAugmentWide did worse than flip + crop, so I dropped it.
- RandomErasing helped. Forcing the model to work with part of an image seems to stop it leaning on one region. Flip + crop + erasing was my best combination at this point.
- CutMix did not help, and the model had a harder time learning with it. MixUp was worse than CutMix, and CutMix + MixUp together was worse still. I left all of them out.
- RandAugment made no big difference when I tested it on its own. I kept it and tested it together with the other changes and the longer training schedule, so I can't say how much of the final improvement is down to RandAugment itself.

| Technique | Observation |
|---|---|
| RandomHorizontalFlip + RandomCrop | Significant improvement |
| ColorJitter | Not as good as flip + crop |
| TrivialAugmentWide | Lower than flip + crop |
| RandomErasing | Improved performance |
| CutMix | Reduced test performance |
| MixUp | Worse than CutMix |
| CutMix + MixUp | Worse than either alone |
| RandAugment | No major standalone improvement |

Because I changed several things between experiments, I can't separate how much each one contributed to reducing overfitting.

## 4. Schedulers, Optimizers and the Final Clean Model

Next I tried to see if changing the learning rate during training, or switching optimizer, could push things further. I split the 50,000 training images into 45,000 for training and 5,000 for validation, used the validation set to compare configurations, and used the test set for evaluation.

I tried StepLR, ReduceLROnPlateau and CosineAnnealingLR. I also tried AdamW, which applies weight decay separately from the gradient update instead of folding it into the loss like L2 regularization. AdamW with CosineAnnealingLR worked best for me.

### Final architecture

- 3 convolutional blocks, each with 3 conv layers (3 × 3 kernels with padding)
- Channels increase block by block: 64 → 128 → 256
- Batch Normalization and ReLU in the conv blocks, followed by Max Pooling
- Dropout (p = 0.2) in the classifier

### Final augmentation pipeline

- RandAugment (num_ops=2, magnitude=2)
- RandomHorizontalFlip
- RandomCrop (padding=3)
- RandomErasing (p=0.3)

Inputs are normalized with the CIFAR-10 channel means and standard deviations.

### Training configuration

| Parameter | Value |
|---|---|
| Optimizer | AdamW |
| Initial learning rate | 0.001 |
| Weight decay | 0.0005 |
| Scheduler | CosineAnnealingLR |
| Epochs | 30 |
| Batch size | 128 |
| Train / Validation / Test | 45,000 / 5,000 / 10,000 |

I kept the checkpoint with the lowest validation loss. It reached a clean test accuracy of 91.89% with a test loss of 0.2703, the best clean result in the project.

## 5. Attacking the Model

A high clean accuracy says nothing about what happens when the input is slightly changed. Adversarial attacks add small perturbations that are hard to see but can still make the model predict the wrong class. I implemented two of them, following Madry et al. for the PGD side:

[Towards Deep Learning Models Resistant to Adversarial Attacks – Madry et al. (2018)](https://arxiv.org/abs/1706.06083)

### 5.1 FGSM

FGSM takes one step in the direction that increases the loss, using the sign of the gradient with respect to the input:

$$
x_{adv} = x + \epsilon \cdot \operatorname{sign}(\nabla_x J(\theta,x,y))
$$

where $x$ is the original image, $\epsilon$ controls the size of the perturbation, and $J$ is the loss. I implemented it with PyTorch autograd. With $\epsilon=0$ the model behaves exactly as on clean images, and accuracy drops as $\epsilon$ grows. The perturbed images look almost the same to me, yet the model misclassifies them.

### 5.2 PGD

PGD is the iterative version: random initialization, several small gradient steps, and a projection after each step so the perturbation stays within the $\epsilon$ limit. For my epsilon experiments I used 10 iterations with step size

$$
\alpha = \frac{\epsilon}{4}
$$

which is 2/255 for the main 8/255 comparison. I also tried more iterations to see if the attack would get stronger.

### 5.3 FGSM vs PGD

Under the configurations I tested, PGD was clearly stronger: the loss went up much more at higher epsilons and accuracy dropped further.

| Evaluation (clean model) | Test Accuracy | Test Loss |
|---|---:|---:|
| Clean images | 91.89% | 0.2703 |
| FGSM (8/255) | 8.39% | 9.3832 |
| PGD-10 (8/255) | 0.00% | 48.4285 |

Going from 91.89% to 0.00% with perturbations I can barely see was the clearest sign to me that clean accuracy and robustness are two different things.

Limitation: this PGD result comes from a 10-step attack with random initialization and one evaluation run. Multiple restarts and stronger evaluations would give a more reliable picture, and I try some stronger attacks in Section 9.

## 6. Adversarial Training

To see if I could make the model more robust, I trained it on adversarial images generated during training. I used the same 45,000 / 5,000 / 10,000 split as before, with the validation set used during training and the test set used for evaluation.

### 6.1 FGSM adversarial training

I tried perturbing all batches, 50% of them and 25% of them. Perturbing 50% gave the best balance of training time and robustness: 25% wasn't strong enough, and perturbing everything took much longer without a matching gain. I used ε = 8/255, since smaller values didn't give enough robustness and larger ones made training harder for my model.

### 6.2 PGD adversarial training

Same idea, with randomly initialized PGD perturbations: 50% of batches, ε = 8/255, 10 PGD iterations for the main model (I tried 15 later, see Section 7).

### 6.3 Comparison

| Model | Clean Accuracy | FGSM Accuracy | PGD-10 Accuracy |
|---|---:|---:|---:|
| Clean CNN | 91.89% | 8.39% | 0.00% |
| FGSM-Trained CNN | 82.92% | 46.11% | 20.69% |
| PGD-10-Trained CNN | 81.85% | 46.48% | 40.58% |

Both adversarially trained models lost clean accuracy but became far more robust, and the PGD-trained model beat the FGSM-trained one against both attacks (only slightly against FGSM, by a lot against PGD). This is the trade-off between clean accuracy and robustness.

## 7. Does More PGD Training Help?

I trained another model with 15 PGD iterations and evaluated both models with PGD-10, 20 and 50 at ε = 8/255.

| Training Model | PGD-10 | PGD-20 | PGD-50 |
|---|---:|---:|---:|
| PGD-10 Trained | 40.63% | 39.44% | 39.14% |
| PGD-15 Trained | 40.74% | 39.80% | 39.67% |

PGD-15 was slightly better against PGD (by less than 1 percentage point), but a bit worse on clean data (80.81% vs 81.85%), and it took more than 1000 extra seconds to train. I stayed with PGD-10 as my final robust model.

Note on the numbers: the PGD-10-trained model scores 40.58% in the main comparison and 40.63% here. PGD starts from a random initialization, so the exact accuracy varies a little between evaluation runs.

## 8. PGD-Trained Model at Different Epsilons

I also checked how the final PGD-10-trained model holds up as the attack gets stronger (PGD-10 attacks):

| Epsilon | Test Accuracy | Test Loss |
|---|---:|---:|
| 2/255 | 73.21% | 0.7672 |
| 4/255 | 62.92% | 0.9898 |
| 8/255 | 40.64% | 1.5945 |

Accuracy falls as epsilon grows, as you'd expect. Still, at 8/255 the model keeps 40.64%, compared with 0% for the clean model under the same attack.

## 9. Checking My Evaluation With Stronger Attacks

So far I judged robustness using only FGSM and PGD-10. A model can look robust against these just because the attack is weak (for example a fixed step size, or a loss that stops giving a useful gradient), so I wanted to try attacks that are harder to get away from. I read the paper for each one and ran them at ε = 8/255:

- **APGD-CE:** PGD with a step size that is not fixed. At set checkpoints it checks the progress of the attack and, if necessary, halves the step size and restarts from the best point found so far.
- **APGD-T:** Uses the targeted DLR loss instead of cross entropy. DLR does not change if all the logits are scaled by the same positive factor, unlike cross entropy.
- **FAB:** Tries to find the smallest perturbation that crosses the decision boundary, by repeatedly approximating and projecting towards it.
- **Square:** A black-box attack that uses the loss value and no gradients. It tries random square patches and keeps the ones that improve its attack objective.
- **AutoAttack:** Combines APGD-CE, APGD-T, FAB and Square. An image counts as broken if any of the attacks breaks it.

I also wrote a simplified APGD-CE myself to make sure I understood it. It tracks the best loss and the step size per batch instead of per image, and it has no momentum, so it is not the same as the original. It got 39.53% on the PGD-10-trained model, compared to 39.22% from the torchattacks version. For the results below I used the torchattacks versions.

| Attack | FGSM-Trained | PGD-10-Trained | PGD-15-Trained |
|---|---:|---:|---:|
| APGD-CE | 13.75% | 39.22% | 39.68% |
| APGD-T | 11.78% | 36.80% | 37.08% |
| FAB | 23.05% | 38.83% | 38.80% |
| Square | 47.32% | 53.47% | 52.93% |
| AutoAttack | 11.13% | 36.72% | 37.08% |

What I noticed:

- AutoAttack was at or below every single attack for all three models.
- Square gave the highest accuracy everywhere, higher than all the gradient-based attacks. A black-box attack doing worse than white-box attacks is consistent with the gradients being informative. This alone does not rule out gradient masking.
- APGD-T was the strongest single attack on the PGD-trained models and almost as strong as the whole AutoAttack.
- The PGD-trained models dropped only a few points from PGD-10 (about 40%) to AutoAttack (about 37%). The FGSM-trained model dropped much more.
- The FGSM-trained model changed a lot between two training runs of the same code (about 31% under PGD-10 in one run and about 21% in another), while the PGD-trained model stayed around 40%. So I would not read much into the exact numbers for the FGSM-trained model.

Important: my hardware could not run all the individual attacks at the paper's settings, so I used 10 steps for APGD-CE, APGD-T and FAB, 1000 queries for Square, and the untargeted version of FAB. I used the torchattacks implementation of AutoAttack rather than the official implementation. I have not independently verified that its settings match the official evaluation.

These attack-based accuracies are upper bounds on worst-case robust accuracy and not a guarantee of robustness.

## 10. Experimenting With Different PGD Initializations

The code and results for these experiments are in [HypothesisTesting.ipynb](HypothesisTesting.ipynb).

While reading about the FAB attack, I started thinking about whether changing the initial perturbation of an image before applying PGD could improve adversarial training.

I used the same architecture, data split, optimizer and training schedule as the original PGD-10 model. Around 50% of the training images were kept clean, just as in my original adversarial training.

### 10.1 Reverse-FAB Initialization

My initial idea was to calculate the approximate distance of an image from the competing class boundaries and move the image away from them, instead of moving it towards them like FAB does.

I experimented with different ways of selecting and weighting the boundaries. I ended up using the three smallest signed boundary distances with inverse-distance weighting.

For adversarial training:

- 50% of the training images were clean.
- 25% underwent normal randomly initialized PGD-10.
- 25% underwent Reverse-FAB-initialized PGD-10.

The final perturbation was constrained within 8/255 of the original image.

The model performed worse than the original PGD-10 model against the adversarial attacks I tested.

One possible reason for this could be that PGD spends some of its initial iterations undoing the perturbations generated by Reverse-FAB instead of generating stronger adversarial examples. I have not experimentally verified this explanation.

### 10.2 High-Epsilon PGD Initialization

I then thought about whether using PGD at a higher epsilon for initialization instead of Reverse-FAB would give better results.

My idea was to initially allow PGD to explore a larger perturbation space, then project the perturbed images back within the original epsilon budget before applying normal PGD.

I experimented with different epsilon values, step sizes, iteration counts and percentages of adversarial images undergoing this initialization.

For the implementation currently in the notebook:

| Parameter | Value |
|---|---|
| High epsilon | 12/255 |
| High alpha | 4/255 |
| High-epsilon iterations | 5 |
| Normal epsilon | 8/255 |
| Normal alpha | 2/255 |
| Normal PGD iterations | 10 |
| Adversarial images undergoing high-epsilon initialization | 25% |

The remaining adversarial images underwent normal randomly initialized PGD-10.

### 10.3 Results

These are the results from the latest run of the hypothesis-testing notebook on the complete test dataset of 10,000 images.

All adversarial evaluations were performed at an L-infinity perturbation budget of 8/255. AutoAttack was evaluated using torchattacks with `version="standard"`.

| Evaluation | PGD-10 | Reverse-FAB + PGD-10 | High-Epsilon + PGD-10 |
|---|---:|---:|---:|
| Clean | 81.72% | 81.59% | 81.44% |
| FGSM | 46.44% | 45.83% | 45.13% |
| PGD-10 | 40.55% | 39.54% | 37.64% |
| PGD-20 | 39.37% | 38.31% | 36.17% |
| PGD-50 | 38.95% | 37.85% | 35.61% |
| AutoAttack | 36.72% | 36.11% | 33.43% |

Neither of these configurations performed better than the original PGD-10 model.

Although some of my earlier high-epsilon configurations gave slightly better results, the improvements were small and required additional gradient computations.

I also tried keeping the total number of PGD iterations at 10 by splitting them between high-epsilon and normal PGD, but this performed worse than the original model.

Considering the results and the additional computational cost, I decided to stick with conventional PGD-10 rather than continue fine-tuning these initialization methods.

### 10.4 Limitations

- The experiments were conducted using a single training seed, so small differences in accuracy could also be due to training variability.
- I used the test dataset multiple times while experimenting with different configurations. Ideally, these comparisons should have been performed using the validation dataset.
- I did not compare every configuration against conventional PGD adversarial training with the same computational budget.
- Further experiments would be required to understand why some initialization methods performed worse and whether the small improvements obtained in earlier experiments are reproducible.

The motivation and initial hypotheses behind these experiments were my own. Most of the underlying code, including the architecture, data preprocessing, PGD implementation and original training framework, was written by me.

I took assistance from AI while implementing parts of Reverse-FAB, modifying the training and evaluation code, debugging and understanding some of the mathematical concepts.

These experiments were conducted to test my hypotheses and understand adversarial training better, rather than to claim a novel defense mechanism.

## 11. Takeaways

- CNNs were a big step up from the linear models, and augmentation (flip, crop, erasing) helped in reducing overfitting. CutMix and MixUp didn't help my model.
- AdamW with CosineAnnealingLR gave me the best clean model: 91.89%.
- That same model dropped to 8.39% under FGSM and 0.00% under PGD.
- Adversarial training improved robustness (40.58% under PGD), but it cost about 10 points of clean accuracy. PGD training beat FGSM training, and going from 10 to 15 PGD iterations wasn't worth the extra time for my setup.
- Against the stronger attacks I tested, the PGD-trained model went from about 40% under PGD-10 to about 37% under the torchattacks AutoAttack implementation. The FGSM-trained model fell much further.
- Changing the initialization of PGD did not consistently improve robustness in my experiments.
- Increasing the computational cost of adversarial example generation does not necessarily result in a more robust model.

## 12. What I Want to Try Next

- Stronger evaluation: the official AutoAttack with full settings (on a subset of the test set if needed), and multiple random restarts.
- Gradually increasing epsilon during adversarial training using an epsilon scheduler.
- More epsilon values, step sizes and PGD iteration counts.
- TRADES, compared against standard PGD adversarial training.
- Looking more closely at the accuracy vs robustness trade-off.
- Larger architectures and datasets, once I have the compute.

## How to Run

Requirements: Python, PyTorch, Torchvision, NumPy, Pandas, Matplotlib, Seaborn, Scikit-learn, TorchMetrics, mlxtend, torchattacks.

```bash
git clone https://github.com/PranavAgrawal07/CIFAR-10-Neural-Network-Classification.git
cd CIFAR-10-Neural-Network-Classification
pip install torch torchvision numpy pandas matplotlib seaborn scikit-learn torchmetrics mlxtend torchattacks
```

For GPU support, install a PyTorch build that matches your CUDA version from the official PyTorch guide. I used an Anaconda environment, but a normal pip setup works too.

Then start Jupyter, open `CIFAR-10_Neural_Network_Classification.ipynb` and run the cells in order. CIFAR-10 downloads automatically. PGD adversarial training takes a long time, so a CUDA GPU is recommended.

To run the initialization experiments, open `HypothesisTesting.ipynb`. The notebook loads the original PGD-10-trained model from `models/Best_Robust_Model.pth` and trains the two alternative models from scratch.

Running all the cells will repeat the training and evaluation and overwrite the corresponding saved model checkpoints.

## Project Structure

```text
CIFAR-10-Neural-Network-Classification/
│
├── CIFAR-10_Neural_Network_Classification.ipynb
├── HypothesisTesting.ipynb
│
├── Plot_images/
│   ├── FGSM/
│   ├── PGD/
│   └── Comparison_PGD_FGSM/
│
├── models/
│   ├── best_model.pth
│   ├── Best_Robust_Model.pth
│   ├── FABPGD10_Model.pth
│   └── HighEpsPGD10_Model.pth
│
└── README.md
```

The main notebook contains the classification and adversarial training experiments. The hypothesis-testing notebook contains the experiments with different PGD initialization methods. Plot_images contains the visualizations, and models contains the saved model weights.

## Hardware and Software

| Component | Details |
|---|---|
| CPU | AMD Ryzen 7 7445HS |
| GPU | NVIDIA RTX 4050 Laptop GPU (6 GB VRAM) |
| RAM | 16 GB |
| Python | Python 3 (Anaconda environment) |
| PyTorch | 2.5.1 with CUDA 11.8 |

This project helped me understand how to build and improve a CNN, how fragile it can be, and how adversarial training can make it harder to fool. It also helped me understand why an idea that seems promising initially might not necessarily work when tested experimentally.
