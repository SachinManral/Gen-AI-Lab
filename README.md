# Generative and Explainable AI Laboratory

A collection of practical laboratory assignments for the B.Tech. (AIML) programme, covering data analysis, generative deep learning, diffusion models, transformer fine-tuning, text generation, and explainable AI.

The work is organized as Jupyter notebooks and is intended to run in **Google Colab** or a local Jupyter environment.

## Repository Contents

| Assignment | Notebook | Coverage |
|---|---|---|
| Lab 01A | [Data Wrangling & Exploratory Data Analysis](23SCSE1180412_SachinManral_Lab01A.ipynb) | Data quality checks, missing values, duplicates, Pandas, NumPy, Matplotlib and Seaborn |
| Lab 01B | [Titanic Dataset Analysis](23SCSE1180412_SachinManral_Lab01B.ipynb) | Titanic passenger data, data cleaning and exploratory analysis |
| Lab 01 (Iris) | [Iris Dataset Analysis](23SCSE1180412_SachinManral_Lab01_Iris.ipynb) | Iris dataset exploration, feature distributions and visual analysis |
| Lab 04 | [GAN Implementation and Training](23SCSE1180412_SachinManral_Lab04.ipynb) | Generator and Discriminator, MNIST, adversarial training and generated images |
| Lab 05 | [GAN Components and Dimension Analysis](23SCSE1180412_SachinManral_Lab05.ipynb) | Generator/Discriminator architecture, trainable parameters, tensor dimensions and forward-pass testing |
| Lab 06 | [GAN Loss Functions and Stability Analysis](23SCSE1180412_SachinManral_Lab06.ipynb) | Binary Cross Entropy, GAN training, loss monitoring and stability analysis |
| Lab 07A | [Conditional GAN (cGAN)](23SCSE1180412_SachinManral_Lab07A.ipynb) | Label-conditioned Generator and Discriminator, class-specific MNIST generation |
| Lab 08A | [StyleGAN-Inspired Model](23SCSE1180412_SachinManral_Lab08A.ipynb) | Mapping Network, AdaIN, style-based synthesis, training analysis and latent-space interpolation |
| Lab 09A | [Diffusion Models (DDPM)](23SCSE1180412_SachinManral_Lab09A.ipynb) | Forward diffusion, noise prediction, training losses and reverse sampling on MNIST |
| Lab LIME | [LIME for Model Explanation](23SCSE1180412_SachinManral_LabLIME.ipynb) | Text classification, local explanations, global model coefficients and explanation stability |
| Lab FT | [Fine-Tuning a Transformer](23SCSE1180412_SachinManral_LabFT.ipynb) | DistilBERT fine-tuning for IMDB sentiment classification, evaluation and error analysis |
| Lab GPT | [Text Generation with Pre-trained GPT-2](23SCSE1180412_SachinManral_LabGPT.ipynb) | Greedy and beam decoding, top-k/top-p sampling, temperature and prompt experiments |

## Tools and Libraries

The notebooks use the following tools and libraries where relevant:

- **Language:** Python
- **Data analysis:** Pandas, NumPy
- **Visualization:** Matplotlib, Seaborn
- **Deep learning:** PyTorch, torchvision
- **Machine learning:** scikit-learn
- **Explainability:** LIME
- **Natural language processing:** Hugging Face Transformers, Datasets, Evaluate and Accelerate

## Running the Notebooks

### Google Colab

1. Open a notebook from the repository.
2. Select **Open in Colab** or upload the notebook to Google Colab.
3. Select a runtime (GPU where appropriate for deep-learning experiments).
4. Run the notebook cells in order.

Some notebooks install or check their own additional dependencies. Dataset downloads and model downloads may require an internet connection.

### Local Jupyter Environment

Create and activate a Python virtual environment, then install the libraries needed by the notebooks. A general installation command is:

```bash
python -m pip install --upgrade pip
python -m pip install numpy pandas matplotlib seaborn scikit-learn torch torchvision lime transformers datasets evaluate accelerate jupyter
```

Launch Jupyter:

```bash
jupyter notebook
```

Depending on the notebook and your hardware, PyTorch may need to be installed separately with the appropriate CPU or CUDA build. GPU availability is not required for every notebook, but training time may increase on CPU.

## Notes

- The notebooks contain assignment explanations, implementation code, and saved outputs where available.
- Results depend on the runtime, installed library versions, available hardware, and whether cells are rerun.
- Lab 08A is a compact **StyleGAN-inspired educational implementation** using a Mapping Network and AdaIN; it is not a full reproduction of the original StyleGAN architecture.
- The Lab 09A notebook focuses on DDPM-style diffusion experiments on MNIST; the inclusion of Stable Diffusion in the assignment title does not mean a full Stable Diffusion model is implemented here.
