# Investment Banking Marketing Mix Model

A Bayesian Marketing Mix Model (MMM) built using **Google Meridian** to measure the contribution of marketing channels towards weekly qualified leads and identify optimal budget allocations.

The project demonstrates an end-to-end marketing analytics workflow, combining Bayesian modelling, GPU-based training, and asynchronous model serving on AWS SageMaker.

> **Project Status:** Development in progress. Meridian training and SageMaker deployment have not yet been validated end to end. The project currently uses synthetic marketing data.

## Overview

Marketing teams invest across multiple channels, but understanding which channels actually contribute to business outcomes is challenging. Traditional attribution models often overlook delayed marketing effects, diminishing returns, and external market conditions.

This project explores how a Bayesian Marketing Mix Model can help an investment bank:

- Estimate the contribution of individual marketing channels.
- Account for delayed effects through adstock.
- Model diminishing returns through saturation.
- Understand uncertainty in channel-level ROI estimates.
- Recommend an optimal allocation of a fixed marketing budget.

The target variable is **weekly qualified leads**, rather than revenue, providing a more frequent signal for modelling.

## Architecture

The solution separates model training from model serving.

```mermaid
flowchart TD
    A[Synthetic Marketing Data] --> B[Google Colab]
    B --> C[GPU-based Meridian Training]
    C --> D[Model Diagnostics & Budget Optimisation]
    D --> E[Save Model Artifact]
    E --> F[Amazon S3]
    F --> G[AWS SageMaker]
    G --> H[Async Inference Endpoint]
    H --> I[Budget Allocation Response]
```

**Training:** Google Colab with GPU acceleration.

**Model Storage:** Amazon S3.

**Inference:** AWS SageMaker asynchronous endpoint.

**Modelling Framework:** Google Meridian 2.3.0.

## Tech Stack

| Component               | Technology                  |
| ----------------------- | --------------------------- |
| Language                | Python                      |
| Data Processing         | Pandas, NumPy               |
| Marketing Mix Modelling | Google Meridian             |
| Statistical Approach    | Bayesian Regression, MCMC   |
| Training Environment    | Google Colab (T4 GPU)       |
| Cloud Storage           | Amazon S3                   |
| Model Serving           | AWS SageMaker               |
| Cloud SDK               | Boto3, SageMaker Python SDK |

## Marketing Channels

The synthetic dataset represents six marketing channels:

- Paid Search
- Paid Social
- Display Advertising
- Email Marketing
- Events
- Webinars

Each channel is represented through weekly spend and exposure variables.

Since the synthetic dataset does not contain actual impression or engagement data, spend is used as a proxy for exposure. This is a modelling simplification rather than a recommended production approach.

## Modelling Approach

### 1. Data Preparation

The dataset contains weekly marketing spend, channel exposure, qualified leads, and external business controls.

External variables include:

- M&A market index
- Policy interest rate
- Competitor marketing spend

These controls help account for external factors that could influence lead generation independently of marketing activity.

### 2. Bayesian Marketing Mix Model

The project uses Google's Meridian framework to estimate channel-level marketing contributions.

Two important marketing effects are incorporated:

**Adstock (Carryover Effect)**

Marketing impact does not necessarily stop when a campaign ends. Adstock captures how the effect of marketing activity carries over into subsequent weeks.

**Saturation (Diminishing Returns)**

Increasing marketing spend does not produce proportional increases in leads indefinitely. Meridian uses a Hill saturation curve to model diminishing returns.

### 3. Bayesian Inference

The model uses Bayesian inference to estimate marketing effectiveness while accounting for uncertainty.

Key components include:

- ROI priors using a LogNormal distribution.
- Prior sampling to understand initial assumptions.
- Posterior sampling using four MCMC chains.
- R-hat diagnostics to evaluate convergence.

The posterior distributions provide a more informative view of channel effectiveness than relying on single-point estimates.

### 4. Budget Optimisation

Once the model is fitted, Meridian's budget optimiser is used to recommend how the available marketing budget should be distributed.

The optimiser considers estimated channel effectiveness, marginal returns, and constraints on budget movement.

The objective is to identify a more efficient allocation rather than simply assigning more money to channels with historically higher spend.

## Training Configuration

The initial training configuration uses:

| Parameter        | Configuration         |
| ---------------- | --------------------- |
| Framework        | Google Meridian 2.3.0 |
| Hardware         | Google Colab T4 GPU   |
| MCMC Chains      | 4                     |
| Adaptation Draws | 1,000                 |
| Burn-in Draws    | 500                   |
| Posterior Draws  | 1,000 per chain       |
| Prior Draws      | 500                   |
| KPI Type         | Non-revenue           |

These are the configured sampling parameters, not verified training results.

## AWS Deployment

The trained Meridian model is intended to be served through an asynchronous SageMaker endpoint.

### Deployment Workflow

1. Export the trained model using Meridian's model-saving functionality.
2. Package the model and inference code into `model.tar.gz`.
3. Upload the artifact to Amazon S3.
4. Configure SageMaker with the model artifact and inference dependencies.
5. Deploy an asynchronous inference endpoint.
6. Submit optimisation requests using an S3 input location.
7. Retrieve the resulting budget allocation from S3.

### Inference Design

The inference container implements four standard functions:

| Function     | Responsibility                 |
| ------------ | ------------------------------ |
| `model_fn`   | Loads the saved Meridian model |
| `input_fn`   | Parses incoming JSON requests  |
| `predict_fn` | Runs budget optimisation       |
| `output_fn`  | Serialises the response        |

A PyTorch-based SageMaker inference image is planned as the serving environment. PyTorch is not used by Meridian for the underlying model computations in this implementation.

Asynchronous inference is selected because optimisation requests may take longer than typical real-time prediction requests.

## Example Use Case

Consider an investment bank with a weekly marketing budget of **$125,000**.

The model is intended to evaluate how this budget could be distributed across six marketing channels based on estimated returns and diminishing marginal effectiveness.

The initial synthetic dataset represents 156 weeks of marketing activity.

For ROI calculations, the project assumes a lead value of $5,000. This is an illustrative assumption, not an observed business metric.

## Project Structure

```text
ib-marketing-mix-model/
│
├── data/
│   └── ib_marketing.csv
│
├── notebooks/
│   └── meridian_training.ipynb
│
├── src/
│   └── inference.py
│
├── deployment/
│   ├── requirements.txt
│   └── deploy.py
│
├── README.md
└── .gitignore
```

_The structure above represents the intended organisation of the project._

## Getting Started

### Prerequisites

- Python
- Google Colab with GPU access
- AWS account with SageMaker and S3 permissions
- An S3 bucket in 'YOUR-REGION'
- SageMaker execution role with the required permissions

### 1. Clone the Repository

```bash
git clone https://github.com/sohammhatre10/ib-marketing-mix-model.git

cd ib-marketing-mix-model
```

### 2. Install Dependencies

```bash
pip install "google-meridian[colab,schema]==2.3.0"
pip install "sagemaker<3" boto3
```

### 3. Configure AWS Credentials

For local development:

```bash
aws configure
```

For Colab, use Google Colab Secrets to securely provide the required AWS credentials.

Avoid hardcoding credentials or committing access keys to GitHub.

### 4. Train the Model

Open the training notebook in Google Colab, select a T4 GPU runtime, and execute the data preparation, Meridian model fitting, diagnostics, and optimisation workflow.

### 5. Deploy to SageMaker

After training, package the model artifact, upload it to S3, and execute the deployment workflow.

Refer to the deployment scripts for the inference configuration.

## Limitations and Assumptions

This project is currently a proof of concept and has several limitations:

- **Synthetic data:** Results cannot be interpreted as actual investment banking marketing performance.
- **Exposure proxy:** Spend is used instead of actual impressions, attendees, or engagement metrics.
- **Assumed lead value:** ROI calculations depend on an illustrative $5,000 value per qualified lead.
- **Aggregated data:** The model operates on national weekly data rather than regional or customer-level observations.
- **Missing business controls:** Relationship banker activity and other potential demand drivers are not included.
- **Causal interpretation:** Modelled channel contributions are not proof of causality without experimental validation.

## Future Improvements

- Integrate actual marketing spend and exposure data.
- Incorporate regional and campaign-level variations.
- Validate channel effectiveness through controlled lift experiments.
- Introduce scheduled model retraining.
- Implement monitoring for data and model drift.
- Build a production-ready inference container with pinned dependencies.
- Automate cloud infrastructure provisioning using Infrastructure as Code.

## References

- [Google Meridian Documentation](https://developers.google.com/meridian)
- [Google Meridian GitHub Repository](https://github.com/google/meridian)
- [Amazon SageMaker Documentation](https://docs.aws.amazon.com/sagemaker/)
- [Amazon S3 Documentation](https://docs.aws.amazon.com/s3/)

---

**Built as an exploration of Bayesian Marketing Mix Modelling, marketing budget optimisation, and cloud-based ML deployment.**
