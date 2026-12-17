# Antigravity Build Brief

## Explainable AI-Driven Clinical Decision Support for Multi-Disease Detection

**Document type:** Product Requirements Document (PRD) + Software
Requirements Specification (SRS/SRD) + Technical Design Brief + Security
Requirements\
**Project type:** Academic research prototype\
**Primary users:** Project developer, academic evaluator, demonstration
users\
**Status:** Initial implementation specification\
**Important:** This application is an educational research prototype,
not a medical device or diagnostic system.

------------------------------------------------------------------------

# 1. Instructions to the AI Development Agent

You are acting as a senior full-stack Python engineer, machine-learning
engineer, application security engineer, and technical architect.

Build this project incrementally in the current workspace. Do not
generate a large collection of untested files in one pass. First inspect
the workspace, then produce an implementation plan, scaffold the
project, and implement one milestone at a time.

## Mandatory working rules

1.  **Understand before coding.** Inspect the existing workspace and
    identify its current state. Do not overwrite existing user work
    without asking.
2.  **Create project documentation first.** Add this specification to
    the repository as `docs/PROJECT_SPECIFICATION.md` if it is not
    already present. Also create a concise `README.md`,
    `docs/ARCHITECTURE.md`, `docs/SECURITY.md`, and
    `docs/ML_METHODOLOGY.md`.
3.  **Use a modular architecture.** Keep data processing, model
    training, inference, explainability, UI, authentication, and
    persistence separate.
4.  **Build the ML engine before the complete UI.** First make one
    disease pipeline work end-to-end, then repeat the pattern for the
    other two.
5.  **Do not fabricate results.** Never invent dataset records, model
    metrics, research findings, citations, or performance claims.
    Clearly label demo/sample data.
6.  **No medical claims.** Never describe outputs as diagnoses, clinical
    risk assessments, or recommendations for treatment. The lung module
    predicts a dataset-recorded survey label only.
7.  **Validate every stage.** Run tests, lint/type checks where
    configured, and verify the application after each milestone. Fix
    errors before proceeding.
8.  **Explain important decisions.** Maintain an implementation
    checklist and record any deviation from this specification.
9.  **Do not add unnecessary complexity.** Do not introduce deep
    learning, cloud infrastructure, microservices, external prediction
    APIs, or paid services unless explicitly approved.
10. **Ask before consequential choices.** If a dataset is ambiguous, a
    schema is incompatible, a dependency requires a major architectural
    change, or an existing file may be overwritten, explain the issue
    and ask for confirmation.

At the beginning, respond with: - A brief understanding of the
project. - Workspace findings. - Proposed architecture and folder
structure. - Milestones and dependencies. - Any critical assumptions or
unresolved decisions.

Then begin Milestone 0 (project setup and documentation). Do not claim
that the full project is complete until all acceptance criteria and
tests have passed.

------------------------------------------------------------------------

# 2. Product Overview

## 2.1 Product name

**Explainable AI-Driven Clinical Decision Support for Multi-Disease
Detection**

## 2.2 Product vision

Develop a modular web-based academic prototype that brings three
independent machine-learning classification tasks into one application.
Users can select a task, enter the relevant dataset features, receive
the model's dataset-defined output, and inspect an explanation of the
model behaviour using SHAP.

The application will also provide basic user authentication and
prediction-history functionality.

## 2.3 Problem statement

Many academic disease-prediction prototypes focus on a single condition,
provide limited explanation of model outputs, or do not sufficiently
document validation. This project aims to demonstrate how several
independent tabular classification tasks can be presented in one
application with transparent model evaluation and per-prediction
explanations.

## 2.4 Project objectives

1.  Build three independent classification pipelines:
    -   Diabetes dataset outcome prediction.
    -   Cleveland heart-disease dataset target prediction.
    -   Lung-cancer survey-label prediction.
2.  Compare Logistic Regression and Random Forest for each task.
3.  Optionally evaluate XGBoost as an additional experiment after the
    required models work.
4.  Apply appropriate preprocessing without data leakage.
5.  Evaluate models using stratified cross-validation and a held-out
    test set where the dataset size and class counts permit.
6.  Explain individual model outputs using SHAP.
7.  Build a Streamlit application to access the three prediction
    modules.
8.  Store user accounts and prediction-history records using SQLite for
    the local academic prototype.
9.  Provide reproducible documentation of datasets, preprocessing,
    evaluation, limitations, and software setup.

## 2.5 Out of scope

The initial release must not include: - Real clinical deployment or use
in patient care. - Medical diagnosis, treatment recommendations, or
emergency triage. - Medical-record integration or hospital-system
integration. - CT image analysis, pathology analysis, or OCR report
parsing. - A single model trained by merging all three datasets. -
Deep-learning models unless separately approved as a research
extension. - Cloud-hosted patient data or external prediction APIs. -
Claims of clinical validation, clinical safety, or generalization to all
populations.

------------------------------------------------------------------------

# 3. Intended Users and Roles

## 3.1 Visitor / unauthenticated user

-   View the application landing page and educational disclaimer.
-   Access sign-in and registration screens.
-   Must not access protected prediction history or administrative
    pages.

## 3.2 Registered user

-   Sign in and sign out.
-   View the dashboard.
-   Select one of the three prediction modules.
-   Enter valid dataset-compatible feature values.
-   View the model output and its SHAP explanation.
-   View only their own saved prediction history.
-   Delete their own history records if this feature is implemented.

## 3.3 Administrator

-   Access a protected admin area.
-   View basic user-account metadata.
-   Disable or reactivate accounts if supported.
-   View aggregate application information that does not expose
    unnecessary personal or health-related data.
-   Must not be able to silently change model results or alter
    evaluation records.

For the first working version, prioritize a secure single-user/local
demonstration if full role management would delay the ML work. Implement
admin features only after authentication and authorization are tested.

------------------------------------------------------------------------

# 4. Functional Requirements

Requirements are assigned IDs so they can be tested and tracked.

## 4.1 Application and navigation

-   **FR-001:** The application shall provide a clear landing page
    describing the academic purpose and limitations.
-   **FR-002:** The application shall display a persistent disclaimer
    that it is not a medical diagnostic tool.
-   **FR-003:** The application shall provide navigation to the
    dashboard and three independent prediction modules.
-   **FR-004:** The application shall display model and dataset
    information, including the dataset version where known.
-   **FR-005:** The application shall show a helpful error message when
    a model or required data file is unavailable. It must not silently
    substitute a different model.

## 4.2 Authentication and authorization

-   **FR-010:** Users shall be able to register with a unique username
    or email identifier.
-   **FR-011:** Users shall be able to sign in and sign out.
-   **FR-012:** Passwords shall be stored only as secure password
    hashes.
-   **FR-013:** Protected pages and actions shall verify the
    authenticated user's identity and role on the server side.
-   **FR-014:** Users shall only be able to access their own
    prediction-history records.
-   **FR-015:** Admin-only actions shall be protected by explicit role
    checks.
-   **FR-016:** Registration shall validate inputs and prevent duplicate
    accounts.

## 4.3 Disease prediction modules

Each module must have its own: - Dataset and dataset documentation. -
Feature schema. - Data validation rules. - Preprocessing pipeline. -
Trained model artifact. - Evaluation report. - SHAP explanation
configuration.

### Diabetes module

-   **FR-020:** Accept the feature fields present in the selected Pima
    Indians Diabetes dataset version.
-   **FR-021:** Validate data types and allowed ranges before inference.
-   **FR-022:** Apply the exact saved preprocessing and model pipeline.
-   **FR-023:** Display the model's predicted dataset label and, if
    supported, its estimated class probability.
-   **FR-024:** Display a local SHAP explanation for the prediction.

The commonly distributed Pima dataset has 768 rows, eight input
features, and an `Outcome` target. Confirm the exact downloaded file
before finalizing the feature schema. Common fields are `Pregnancies`,
`Glucose`, `BloodPressure`, `SkinThickness`, `Insulin`, `BMI`,
`DiabetesPedigreeFunction`, and `Age`.

Some zero values may represent missing measurements. Do not replace
every zero automatically. Determine feature-specific handling from the
dataset documentation and exploratory analysis.

### Heart-disease module

-   **FR-030:** Accept the feature fields present in the selected UCI
    Cleveland Heart Disease dataset version.
-   **FR-031:** Handle the dataset's missing-value representation
    correctly.
-   **FR-032:** Apply suitable categorical encoding and numerical
    preprocessing.
-   **FR-033:** For the commonly used binary task, document whether
    `num = 0` is treated as the negative dataset label and values `1–4`
    are grouped as the positive dataset label.
-   **FR-034:** Display the predicted dataset label and an estimated
    class probability if supported.
-   **FR-035:** Display a local SHAP explanation.

The commonly used Cleveland subset contains 303 records and 13 commonly
selected input features: `age`, `sex`, `cp`, `trestbps`, `chol`, `fbs`,
`restecg`, `thalach`, `exang`, `oldpeak`, `slope`, `ca`, and `thal`.
Confirm the exact file and column definitions before implementation.

### Lung-cancer survey-label module

-   **FR-040:** Accept only fields present in the selected survey
    dataset.
-   **FR-041:** Validate the survey input categories and numerical
    values.
-   **FR-042:** Apply the correct saved preprocessing and model
    pipeline.
-   **FR-043:** Predict the dataset's recorded `LUNG_CANCER` label only.
-   **FR-044:** Clearly explain that self-reported survey features are
    not equivalent to CT scans, pathology, or confirmed clinical
    records.
-   **FR-045:** Display a local SHAP explanation.

A commonly circulated version includes fields such as `GENDER`, `AGE`,
`SMOKING`, `YELLOW_FINGERS`, `ANXIETY`, `PEER_PRESSURE`,
`CHRONIC DISEASE`, `FATIGUE`, `ALLERGY`, `WHEEZING`,
`ALCOHOL CONSUMING`, `COUGHING`, `SHORTNESS OF BREATH`,
`SWALLOWING DIFFICULTY`, `CHEST PAIN`, and `LUNG_CANCER`. This is not a
guaranteed schema. Inspect the exact downloaded dataset before coding
the form.

## 4.4 Explainability

-   **FR-050:** The application shall use SHAP to explain model outputs.
-   **FR-051:** The application shall provide a local explanation for an
    individual prediction.
-   **FR-052:** The application should provide a global explanation view
    based on the training/evaluation data.
-   **FR-053:** The UI shall explain that SHAP values describe model
    behaviour, not medical causation.
-   **FR-054:** The explanation must correspond to the actual selected
    model and prediction.
-   **FR-055:** The application shall handle SHAP output shapes and
    class selection correctly for the installed SHAP version and model
    type.

Recommended visualizations: - SHAP summary / beeswarm plot for global
behaviour. - SHAP bar plot for global feature importance. - SHAP
waterfall plot for an individual prediction. - A clear explanation of
the model's baseline output and feature contributions where appropriate.

Do not create fake contribution values or use manually invented feature
rankings.

## 4.5 Prediction history

-   **FR-060:** The system shall store a prediction-history record after
    a successful prediction, if history storage is enabled.
-   **FR-061:** A record should include user ID, module name, model
    version, timestamp, predicted dataset label, and a minimal set of
    necessary metadata.
-   **FR-062:** The system shall not store raw input values by default.
    If storing them is required for the demonstration, obtain explicit
    user consent, minimize the fields, and document the privacy
    implications.
-   **FR-063:** A user shall only see their own history.
-   **FR-064:** The system shall display timestamps consistently and
    handle database errors safely.
-   **FR-065:** History records must not be presented as medical
    records.

## 4.6 Model and dataset management

-   **FR-070:** Model artifacts shall be saved separately for each task
    and algorithm.
-   **FR-071:** The application shall load only trusted, locally
    generated model artifacts.
-   **FR-072:** Each model artifact shall have associated metadata:
    dataset identifier/version, target definition, feature list,
    preprocessing description, training date, package versions, and
    evaluation summary.
-   **FR-073:** The app shall detect missing or incompatible model
    artifacts and show a safe error.
-   **FR-074:** Training code shall be separate from inference code.
-   **FR-075:** A reproducible random seed shall be used where
    applicable and documented.

------------------------------------------------------------------------

# 5. Non-Functional Requirements

## 5.1 Usability

-   Clear, consistent, responsive layout.
-   Plain-language field labels and input guidance.
-   Useful validation messages.
-   Avoid unexplained medical terminology.
-   Provide an accessible contrast ratio and keyboard-friendly controls
    where possible.
-   Make the non-diagnostic disclaimer visible, not hidden in a footer
    only.

## 5.2 Performance

-   Load trained model artifacts once per application session/process
    where appropriate.
-   Avoid retraining models on every page load or prediction.
-   Cache only safe, non-user-specific resources.
-   Keep SHAP computation bounded for interactive use.
-   Do not sacrifice correctness or explanation fidelity merely to
    improve speed.

## 5.3 Reliability

-   Validate inputs before calling a model.
-   Handle missing files, malformed data, and database failures
    gracefully.
-   Log technical errors without exposing stack traces or sensitive
    values to users.
-   Ensure the app does not display stale predictions as if they were
    newly calculated.

## 5.4 Maintainability

-   Modular code with clear naming and type hints where practical.
-   Centralized configuration.
-   Pinned or constrained dependencies in `requirements.txt`.
-   Unit tests for preprocessing, inference, explainability,
    authorization, and persistence.
-   Documented setup and reproducible training steps.

## 5.5 Reproducibility

-   Record dataset sources and exact versions.
-   Record package versions and random seeds.
-   Save the complete preprocessing-plus-model pipeline, not only the
    final estimator.
-   Separate training, validation, and final test data.
-   Keep a final test set untouched until model selection is complete.

------------------------------------------------------------------------

# 6. Machine-Learning and Research Requirements

## 6.1 Datasets

Use three independent datasets. Never merge them into a single training
table.

1.  **Diabetes:** Pima Indians Diabetes dataset.
2.  **Heart disease:** UCI Cleveland Heart Disease dataset.
3.  **Lung cancer:** A suitable Kaggle lung-cancer survey dataset, with
    its exact version and provenance verified.

Before training, produce a dataset audit report for each dataset
containing: - Source URL and access date. - File name and version or
dataset identifier. - Row and column counts. - Feature names and data
types. - Target definition and class counts. - Missing values. -
Duplicate rows. - Invalid or unusual values. - Known sampling and
representativeness limitations.

Do not download a dataset from an unverified source merely because its
title appears similar.

## 6.2 Data preparation

-   Separate features and target before preprocessing.
-   Split data with stratification when appropriate and supported by
    class counts.
-   Fit imputers, scalers, encoders, feature selection, and resampling
    only inside training folds.
-   Use Scikit-learn `Pipeline` and `ColumnTransformer`.
-   Apply scaling for algorithms that need or benefit from it, such as
    Logistic Regression.
-   Do not scale tree-based models unnecessarily.
-   Treat categorical and numerical fields appropriately.
-   Document every transformation.
-   Avoid target leakage and post-outcome variables.
-   Do not use the held-out test set for feature selection or
    hyperparameter tuning.

If using SMOTE or another resampling technique, it must be applied only
to training folds, never before the train/test split. Use it only if
justified by the data and evaluation plan.

## 6.3 Required models

For each dataset, train and compare: - Logistic Regression. - Random
Forest Classifier.

Optional extension: - XGBoost only after the required pipeline is stable
and the added dependency is approved.

Use sensible, documented hyperparameter ranges. Avoid excessively large
searches on small datasets.

## 6.4 Validation and evaluation

Use: - Stratified train/test split where class counts permit. -
Stratified five-fold cross-validation where class counts permit. - A
held-out test set for final evaluation. - A fixed random seed for
reproducibility.

Report: - Accuracy. - Precision. - Recall / sensitivity. - Specificity
where useful. - F1-score. - ROC-AUC where appropriate and valid. -
Confusion matrix. - Cross-validation mean and variability.

For potentially imbalanced classes, do not select a model based on
accuracy alone. Discuss the trade-offs between false positives and false
negatives without making clinical recommendations.

Do not claim that a high score proves clinical usefulness. The datasets
are small and historically or survey-specific; generalization to real
clinical populations is not established.

## 6.5 Research integrity

-   Never copy performance numbers from the reference paper as results
    of this implementation.
-   The proposal mentions a reference-paper abstract with Logistic
    Regression, SVM, Random Forest, and XGBoost and some reported
    accuracy values. These are not results of this project.
-   Do not claim to reproduce the reference paper unless the full paper
    and methodology have been obtained and faithfully implemented.
-   Do not claim to implement the paper's Explainability Quality Score
    (XQS) unless its exact formula and validation method have been
    confirmed.
-   Document the actual contribution of this implementation: integration
    of three independent tasks, comparison of selected classifiers, SHAP
    explanations, and transparent evaluation.
-   Cite dataset sources and relevant research in the final report.

------------------------------------------------------------------------

# 7. Technology Stack

Use the following stack unless a concrete compatibility issue is found
and documented.

  -----------------------------------------------------------------------
  Layer                   Technology              Responsibility
  ----------------------- ----------------------- -----------------------
  Language                Python 3.11 or 3.12     Application and ML code

  Data                    Pandas, NumPy           Loading and
                                                  transformation

  ML                      Scikit-learn            Pipelines, classifiers,
                                                  validation

  Explainability          SHAP                    Local and global
                                                  explanations

  Visualization           Matplotlib, Seaborn     Evaluation and
                                                  explanation plots

  Web UI                  Streamlit               User interface

  Persistence             SQLite via Python       Local accounts and
                          `sqlite3`               prediction history

  Model serialization     Joblib                  Trusted local model
                                                  artifacts

  Testing                 Pytest                  Automated tests

  Development             VS Code                 IDE
  -----------------------------------------------------------------------

Avoid adding FastAPI, React, PostgreSQL, Docker, cloud services, or
deep-learning frameworks in the first version. The selected Streamlit +
SQLite architecture is intentional for a manageable local academic
prototype.

Important model-security note: Joblib and pickle-based formats can
execute code when loading malicious files. Only load artifacts generated
and controlled by this project. Never accept model uploads from users.

------------------------------------------------------------------------

# 8. Proposed Architecture

Use a layered, modular architecture:

1.  **Presentation layer:** Streamlit pages and reusable UI components.
2.  **Application/service layer:** authentication, prediction
    orchestration, history operations.
3.  **ML layer:** dataset-specific preprocessing pipelines, trained
    estimators, inference, SHAP explainers.
4.  **Persistence layer:** SQLite repositories and database
    initialization.
5.  **Configuration layer:** environment configuration, paths, and
    application settings.

A prediction flow should be:

1.  User authenticates.
2.  User selects a prediction module.
3.  User enters feature values.
4.  Server-side validation checks the input against the module schema.
5.  The matching saved pipeline transforms the data and generates a
    prediction.
6.  The matching SHAP explainer creates an explanation for that model
    output.
7.  The application displays the dataset-defined output, explanation,
    and limitations.
8.  A minimal history record is stored if enabled and consented to.

Do not let the browser/UI decide authorization, model selection, or
database ownership. Those decisions must be checked in backend code.

------------------------------------------------------------------------

# 9. Suggested Repository Structure

Create a clean structure similar to:

``` text
multi_disease_ai/
│
├── app/
│   ├── main.py
│   ├── pages/
│   │   ├── dashboard.py
│   │   ├── diabetes.py
│   │   ├── heart_disease.py
│   │   ├── lung_survey.py
│   │   ├── history.py
│   │   └── admin.py
│   └── components/
│       ├── disclaimer.py
│       ├── navigation.py
│       ├── prediction_result.py
│       └── shap_visuals.py
│
├── src/
│   ├── config.py
│   ├── auth/
│   │   ├── service.py
│   │   └── password.py
│   ├── database/
│   │   ├── connection.py
│   │   ├── schema.sql
│   │   └── repositories.py
│   ├── datasets/
│   │   ├── audit.py
│   │   └── schemas.py
│   ├── preprocessing/
│   │   ├── diabetes.py
│   │   ├── heart_disease.py
│   │   └── lung_survey.py
│   ├── training/
│   │   ├── train_diabetes.py
│   │   ├── train_heart.py
│   │   ├── train_lung.py
│   │   └── evaluation.py
│   ├── inference/
│   │   ├── model_loader.py
│   │   └── prediction_service.py
│   └── explainability/
│       ├── explainers.py
│       └── plots.py
│
├── datasets/
│   ├── raw/
│   ├── processed/
│   └── DATASET_SOURCES.md
│
├── artifacts/
│   ├── diabetes/
│   ├── heart_disease/
│   └── lung_survey/
│
├── reports/
│   ├── dataset_audits/
│   ├── evaluation/
│   └── figures/
│
├── tests/
│   ├── test_preprocessing.py
│   ├── test_training.py
│   ├── test_inference.py
│   ├── test_explainability.py
│   ├── test_auth.py
│   ├── test_authorization.py
│   └── test_database.py
│
├── docs/
│   ├── PROJECT_SPECIFICATION.md
│   ├── ARCHITECTURE.md
│   ├── SECURITY.md
│   └── ML_METHODOLOGY.md
│
├── .streamlit/
│   └── config.toml
├── .env.example
├── .gitignore
├── requirements.txt
├── README.md
└── run.py
```

The agent may make small improvements to this structure, but must
preserve the separation of responsibilities.

------------------------------------------------------------------------

# 10. User Interface Requirements

Build a clean, modern, professional academic dashboard. The design
should feel trustworthy and calm, not like a hospital diagnostic
product.

## 10.1 Visual direction

-   Professional, minimal interface.
-   Consistent typography, spacing, and color system.
-   Responsive layout.
-   Clear cards for the three independent modules.
-   Accessible contrast.
-   Avoid alarming red/green diagnosis-style badges.
-   Use neutral language such as "model output" and "dataset label".
-   Display the educational disclaimer prominently.

## 10.2 Required pages

### Landing / login

-   Project name and concise explanation.
-   Non-diagnostic disclaimer.
-   Sign-in and registration.
-   No real patient data examples.

### Dashboard

-   Three module cards.
-   Dataset and model status.
-   Project purpose and limitations.
-   Navigation to history if signed in.

### Prediction pages

-   Only the fields appropriate to that dataset.
-   Input help and validation.
-   Submit action.
-   Clear loading and error states.
-   Output label and optional model probability.
-   SHAP explanation and explanation caveat.
-   Dataset and model version information.

### History

-   Current user's own records only.
-   Module and timestamp.
-   Model version.
-   Dataset label output.
-   No unnecessary sensitive input details.

### Admin

-   Admin-only access.
-   Minimal account management.
-   Confirmation before destructive actions.
-   Audit log for privileged actions where feasible.

------------------------------------------------------------------------

# 11. Security and Privacy Requirements

Security is a core requirement, even for a local academic prototype.
Implement the following controls and document any limitations.

## 11.1 Authentication

-   Use a well-maintained password hashing library such as Argon2id via
    a reputable Python package, or bcrypt if Argon2id is unavailable.
-   Never store plaintext passwords.
-   Never log passwords, password hashes, session tokens, or secrets.
-   Enforce reasonable password length and reject excessively long
    input.
-   Use generic login errors so the interface does not reveal whether an
    account exists.
-   Rate-limit repeated login attempts where practical. For a local
    Streamlit app, implement a simple server-side attempt throttle or
    clearly document the limitation.
-   Do not create a hardcoded default administrator password.
-   If bootstrapping an admin account, use a one-time setup process that
    requires a secret supplied through an environment variable and force
    secure credential setup.

## 11.2 Session and authorization

-   Store only the minimum necessary identity and role information in
    the session.
-   Revalidate authorization in service functions for every protected
    operation.
-   Do not trust a user ID, role, or record ID supplied by a UI widget.
-   Query history using both the record ID and the authenticated user
    ID.
-   Clear authentication state on logout.
-   Avoid exposing internal session data in page output or logs.
-   Do not rely only on hiding admin navigation links; enforce admin
    checks in backend functions.

## 11.3 Database security

-   Use parameterized SQL queries exclusively. Never build SQL using
    string concatenation with user input.
-   Apply database constraints, unique indexes, and foreign keys.
-   Use least-privilege access patterns.
-   Keep the SQLite database file out of public/static directories.
-   Restrict file-system permissions where supported.
-   Do not expose database paths or raw SQL errors to users.
-   Use transactions for multi-step writes.
-   Back up the local database securely if backups are implemented.
-   Do not store raw prediction inputs unless necessary and explicitly
    disclosed.

Suggested tables: - `users`: id, username/email, password_hash, role,
is_active, created_at. - `prediction_history`: id, user_id, module,
model_version, predicted_label, created_at, optional consented minimal
metadata. - `audit_log`: id, actor_user_id, action, target_type,
target_id, timestamp, minimal metadata.

Do not store sensitive health information in `audit_log`.

## 11.4 Input validation

-   Validate every field on the server side.
-   Check type, allowed range, category membership, and missing values.
-   Reject NaN, infinity, malformed numbers, and unexpected categories.
-   Do not trust client-side validation alone.
-   Avoid silently coercing invalid values.
-   Do not use raw user input in file paths, SQL statements, shell
    commands, or dynamic imports.
-   Use dataset-specific schemas rather than one shared schema for all
    modules.
-   Show safe, understandable validation messages.

## 11.5 Secrets and configuration

-   Never hardcode secrets, admin passwords, API keys, or credentials.
-   Use environment variables for secrets.
-   Provide `.env.example` with placeholders only.
-   Add `.env`, local database files, private keys, and generated
    sensitive files to `.gitignore`.
-   Do not commit real user data or private datasets unless their
    licensing and privacy conditions permit it.
-   Do not print environment variables in logs or diagnostics.

## 11.6 File and model security

-   Do not allow users to upload model files or Python files.
-   Load only artifacts generated by the trusted local training
    workflow.
-   Treat pickle/joblib artifacts as executable and trusted-only.
-   Validate model metadata against the expected feature schema before
    inference.
-   Do not load arbitrary paths from user input.
-   Keep raw datasets and model artifacts outside any publicly served
    directory.
-   Do not execute shell commands constructed from user input.

## 11.7 Web application security

-   Keep Streamlit and dependencies updated to supported versions.
-   Bind to localhost by default for local development.
-   Do not expose the application publicly without a separate security
    review.
-   If deployed, use HTTPS through a trusted hosting platform or reverse
    proxy.
-   Do not disable Streamlit's security protections to make a feature
    work.
-   Avoid rendering untrusted user content as unsafe HTML.
-   Do not use `unsafe_allow_html=True` with untrusted or
    user-controlled content.
-   Configure upload features as disabled unless a justified requirement
    is approved.
-   Do not expose debug mode or detailed exception traces in
    production/demo deployment.
-   Apply appropriate request and session controls supported by the
    deployment environment.

## 11.8 Privacy and ethical safeguards

-   Do not ask users to enter real patient identifiers.
-   Use synthetic or non-identifying demonstration examples.
-   Explain what information is stored and why.
-   Obtain consent before storing optional prediction input values.
-   Provide a way to clear a user's history if feasible.
-   Do not claim that stored predictions are medical records.
-   Do not claim compliance with HIPAA, GDPR, India's DPDP Act, or any
    other regulation unless a proper legal and technical assessment has
    been completed.
-   Do not use real patient data without appropriate permission,
    governance, and safeguards.

## 11.9 Error handling and logging

-   Show generic user-facing error messages.
-   Log technical details for developers without logging passwords,
    secrets, or raw health inputs.
-   Use Python's logging module.
-   Avoid swallowing exceptions silently.
-   Do not expose stack traces to ordinary users.
-   Log security-relevant events such as failed logins and admin actions
    with minimal metadata.

## 11.10 Security verification checklist

Before declaring the application ready, test: - \[ \] Plaintext
passwords are never stored. - \[ \] Password hashes use the selected
secure algorithm. - \[ \] Duplicate account registration is rejected. -
\[ \] Login errors do not reveal account existence. - \[ \] Repeated
login attempts are throttled or limitation documented. - \[ \]
Unauthenticated users cannot access protected actions. - \[ \] Normal
users cannot access admin functions. - \[ \] A user cannot view another
user's history by changing an ID. - \[ \] SQL injection attempts are
safely handled. - \[ \] Invalid and extreme inputs are rejected. - \[ \]
Secrets and local database files are excluded from Git. - \[ \]
Arbitrary model uploads are not accepted. - \[ \] Only trusted local
model artifacts are loaded. - \[ \] Error messages do not expose
internal details. - \[ \] The disclaimer is visible on all prediction
pages.

------------------------------------------------------------------------

# 12. Testing Strategy and Acceptance Criteria

## 12.1 Unit tests

Test: - Dataset loading and schema checks. - Missing-value handling. -
Categorical encoding. - Numerical scaling. - Train/test split
behaviour. - Model training and serialization. - Model loading and
feature-order consistency. - Prediction output shape and valid labels. -
SHAP explanation generation. - Password hashing and verification. -
Database repository methods. - Ownership checks and admin
authorization. - Input validation.

## 12.2 Integration tests

Test: - Each disease module from validated input to model output. - Each
module's output to SHAP explanation. - Successful prediction to history
persistence. - Login to protected dashboard. - User history isolation. -
Admin-only operations. - Graceful behaviour when an artifact or database
is missing.

## 12.3 Acceptance criteria

The first complete release is acceptable only when:

1.  All three datasets have documented provenance and inspected schemas.
2.  Each dataset has its own preprocessing and model pipeline.
3.  Logistic Regression and Random Forest have been trained and compared
    for each task.
4.  Preprocessing is fitted only on training data/folds.
5.  Cross-validation and held-out test evaluation are documented where
    feasible.
6.  Metrics are calculated from actual model runs, not copied or
    fabricated.
7.  Each module generates a valid prediction from valid input.
8.  Each module generates a corresponding SHAP explanation.
9.  The Streamlit application supports navigation between all three
    modules.
10. The educational disclaimer is visible.
11. Authentication and authorization tests pass if authentication is
    enabled.
12. Prediction history is scoped to the authenticated user.
13. Security checks in Section 11.10 pass or have documented
    limitations.
14. README setup instructions work in a clean environment.
15. No unresolved critical errors remain.

------------------------------------------------------------------------

# 13. Implementation Milestones

Work in this order. Do not skip ahead to decorative UI before the model
pipeline is verified.

## Milestone 0 --- Workspace inspection and setup

-   Inspect existing files.
-   Create virtual environment instructions.
-   Create folder structure.
-   Create documentation.
-   Add `.gitignore`, `.env.example`, and dependency file.
-   Confirm Python version and dependency compatibility.

**Exit condition:** Project scaffolding and documentation exist; setup
instructions are reproducible.

## Milestone 1 --- Dataset acquisition and audit

-   Identify authoritative dataset sources.
-   Ask the developer to provide/download files if access is
    unavailable.
-   Confirm exact filenames, columns, target labels, and licenses.
-   Generate audit reports and class distribution plots.
-   Resolve missing-value and label-mapping decisions.

**Exit condition:** All three dataset schemas and target definitions are
confirmed. Do not invent or assume missing schemas.

## Milestone 2 --- Diabetes ML pipeline

-   Implement diabetes preprocessing.
-   Train Logistic Regression and Random Forest.
-   Evaluate with cross-validation and held-out test data.
-   Save the complete selected pipeline and metadata.
-   Generate local and global SHAP explanations.
-   Write tests.

**Exit condition:** Diabetes inference and explanations work from a
clean process using the saved artifact.

## Milestone 3 --- Heart disease ML pipeline

Repeat the tested pattern for the Cleveland dataset. Carefully document
missing values and binary target mapping.

**Exit condition:** Heart inference and explanations work and tests
pass.

## Milestone 4 --- Lung survey ML pipeline

Repeat the pattern for the verified survey dataset. Document the
limitations of self-reported survey labels.

**Exit condition:** Lung survey-label inference and explanations work
and tests pass.

## Milestone 5 --- Streamlit interface

-   Build landing page and dashboard.
-   Add three prediction forms.
-   Connect each form to the correct inference service.
-   Display model outputs and SHAP plots.
-   Add prominent disclaimers and helpful validation messages.

**Exit condition:** All three end-to-end flows work through the UI.

## Milestone 6 --- Database and authentication

-   Implement SQLite schema and repositories.
-   Add password hashing.
-   Add login/logout and server-side authorization.
-   Add prediction history with user ownership checks.
-   Add admin functionality only if time permits.
-   Test security cases.

**Exit condition:** Authentication, authorization, and history tests
pass.

## Milestone 7 --- Final QA and research documentation

-   Run all tests.
-   Review leakage and evaluation methodology.
-   Verify metrics and plots against generated reports.
-   Check privacy and security controls.
-   Finalize README and project report material.
-   Record limitations and future work.

**Exit condition:** Acceptance criteria are met and no unsupported
claims remain.

------------------------------------------------------------------------

# 14. Developer Workflow and Git Practices

-   Initialize Git if the workspace is not already a repository.
-   Use meaningful commits after each milestone.
-   Never commit `.env`, database files containing user data, private
    credentials, or restricted datasets.
-   Keep large generated artifacts out of Git unless there is a
    deliberate reason to version them.
-   Include a `.gitignore` suitable for Python, VS Code, Streamlit,
    virtual environments, SQLite, and Jupyter.
-   Keep a `CHANGELOG.md` or milestone notes if the project grows.
-   Before adding a new dependency, explain why it is needed.
-   Pin tested versions or use compatible version ranges.
-   Do not silently upgrade packages if it breaks SHAP, NumPy, or
    Scikit-learn compatibility.

Suggested developer commands (adjust to the actual project setup):

``` bash
# Create and activate virtual environment (Windows PowerShell)
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# Install dependencies
python -m pip install --upgrade pip
pip install -r requirements.txt

# Run tests
pytest -q

# Run the Streamlit application
streamlit run app/main.py
```

------------------------------------------------------------------------

# 15. Risks, Assumptions, and Open Decisions

The agent must keep an `OPEN_QUESTIONS.md` file and update it as
decisions are resolved.

Current known open decisions:

1.  Exact Kaggle lung survey dataset and version.
2.  Whether the full IEEE reference paper is available and whether its
    XQS method can be verified.
3.  Exact feature schema and category coding for all downloaded dataset
    versions.
4.  Whether registration/admin functionality is mandatory for the first
    academic demonstration.
5.  Whether prediction history stores only outputs or also consented
    input values.
6.  Final deployment target, if any. Default is local execution.
7.  Whether XGBoost is included as an optional experiment.

Known risks:

-   Small datasets may produce unstable performance estimates.
-   The Pima dataset has population and historical limitations.
-   Cleveland heart data is small and has missing-value considerations.
-   The lung survey dataset may be self-reported and may not represent
    confirmed disease status.
-   High test metrics do not establish clinical validity.
-   SHAP explanations may be misunderstood as causal or medical
    explanations.
-   Streamlit session behaviour requires careful authentication design.
-   Serialized model artifacts must be treated as trusted executable
    files.

------------------------------------------------------------------------

# 16. Required Documentation Deliverables

The agent must maintain:

-   `README.md` --- project overview, installation, run instructions,
    limitations.
-   `docs/PROJECT_SPECIFICATION.md` --- this complete specification.
-   `docs/ARCHITECTURE.md` --- component responsibilities and data flow.
-   `docs/SECURITY.md` --- implemented controls and known limitations.
-   `docs/ML_METHODOLOGY.md` --- dataset sources, preprocessing, models,
    validation, metrics, SHAP.
-   `datasets/DATASET_SOURCES.md` --- exact sources, versions, licenses,
    and access dates.
-   `OPEN_QUESTIONS.md` --- unresolved decisions.
-   `requirements.txt` --- dependencies.
-   `.env.example` --- configuration placeholders only.
-   `.gitignore` --- excludes secrets, local data, environments, and
    generated files.
-   Tests under `tests/`.

------------------------------------------------------------------------

# 17. Final Instruction to Antigravity

Start by inspecting the current workspace and presenting the
implementation plan. Then create the documentation and project skeleton.

**Do not attempt to finish every feature in one generation.** Work
milestone by milestone, verify each milestone, and keep the project
runnable.

The most important priorities are:

1.  Correct dataset understanding.
2.  Leakage-free machine-learning methodology.
3.  Reproducible model training and evaluation.
4.  Accurate SHAP explanations.
5.  Secure handling of accounts and prediction history.
6.  A clear, usable Streamlit interface.
7.  Honest documentation of limitations.

If a dataset, model, result, dependency, or security decision is
uncertain, stop and ask rather than inventing an answer.

The completed product must remain an educational research prototype. It
must never present its outputs as medical diagnoses or as a substitute
for qualified healthcare professionals.
