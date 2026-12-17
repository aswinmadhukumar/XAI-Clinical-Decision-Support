"""Input schemas for the three prediction tasks.

Each task has its own dataset, features and target; they are never merged.

Codings match the files profiled for this project (Kaggle Pima diabetes.csv,
UCI processed.cleveland.data, Kaggle "survey lung cancer.csv") and the training
scripts in ../training. Zero in a diabetes measurement field means "not measured"
and is imputed by the model pipeline.
"""
from dataclasses import dataclass, field
import math


@dataclass
class Feature:
    name: str                 # column name in the dataset
    label: str                # label shown in the form
    kind: str = "number"      # "number" or "select"
    min: float | None = None
    max: float | None = None
    default: float | int | str = 0
    step: float | None = None
    options: dict = field(default_factory=dict)  # select: {stored value: display text}
    help: str = ""
    unit: str = ""            # short unit shown next to values, e.g. "mg/dL"


@dataclass
class Task:
    key: str
    title: str
    target: str
    positive_label: str
    negative_label: str
    dataset: str
    features: list[Feature]
    caveat: str = ""
    icon: str = ""
    summary: str = ""
    groups: list[tuple[str, list[str]]] = field(default_factory=list)  # form sections

    @property
    def feature_names(self) -> list[str]:
        return [f.name for f in self.features]

    def feature(self, name: str) -> Feature:
        return next(f for f in self.features if f.name == name)

    def form_groups(self) -> list[tuple[str, list[Feature]]]:
        """Form sections in display order; any feature not listed goes in a final 'Other' group."""
        if not self.groups:
            return [("Inputs", list(self.features))]
        seen: set[str] = set()
        out = []
        for title, names in self.groups:
            feats = [self.feature(n) for n in names if n in self.feature_names]
            seen.update(f.name for f in feats)
            if feats:
                out.append((title, feats))
        rest = [f for f in self.features if f.name not in seen]
        if rest:
            out.append(("Other", rest))
        return out


YES_NO_12 = {1: "No", 2: "Yes"}  # confirmed in the downloaded survey file: 1 = No, 2 = Yes
NOT_MEASURED = " Enter 0 if not measured; the model's pipeline fills it in."

DIABETES = Task(
    key="diabetes",
    title="Diabetes",
    target="Outcome",
    positive_label="Outcome = 1 (diabetes recorded)",
    negative_label="Outcome = 0 (no diabetes recorded)",
    dataset="Pima Indians Diabetes Database (Kaggle / originally NIDDK)",
    icon="💧",
    summary="Eight routine measurements from the Pima Indians Diabetes Database.",
    features=[
        Feature("Pregnancies", "Pregnancies", min=0, max=20, default=1, step=1, unit="count",
                help="Number of times pregnant. Enter 0 if none or not applicable."),
        Feature("Glucose", "Plasma glucose (mg/dL, 2-hour OGTT)", min=0, max=250, default=110, step=1, unit="mg/dL",
                help="Plasma glucose 2 hours into an oral glucose tolerance test." + NOT_MEASURED),
        Feature("BloodPressure", "Diastolic blood pressure (mm Hg)", min=0, max=150, default=70, step=1, unit="mm Hg",
                help="The lower blood-pressure number." + NOT_MEASURED),
        Feature("SkinThickness", "Triceps skinfold thickness (mm)", min=0, max=100, default=20, step=1, unit="mm",
                help="Skinfold thickness at the back of the upper arm." + NOT_MEASURED),
        Feature("Insulin", "2-hour serum insulin (mu U/mL)", min=0, max=900, default=80, step=1, unit="mu U/mL",
                help="Serum insulin 2 hours into the glucose tolerance test." + NOT_MEASURED),
        Feature("BMI", "Body mass index (kg/m²)", min=0.0, max=70.0, default=28.0, step=0.1, unit="kg/m²",
                help="Weight in kilograms divided by height in metres squared." + NOT_MEASURED),
        Feature("DiabetesPedigreeFunction", "Diabetes pedigree function", min=0.0, max=3.0, default=0.4, step=0.01,
                help="A score summarising family history of diabetes. In the dataset it ranges from about 0.08 to 2.4."),
        Feature("Age", "Age (years)", min=18, max=100, default=35, step=1, unit="years",
                help="The dataset covers women aged 21 to 81."),
    ],
    groups=[
        ("Background", ["Age", "Pregnancies", "DiabetesPedigreeFunction"]),
        ("Measurements", ["Glucose", "BloodPressure", "Insulin", "BMI", "SkinThickness"]),
    ],
    caveat="Small, historically specific cohort (Pima women aged 21+). Zero values in some columns may mean 'not measured'.",
)

HEART = Task(
    key="heart",
    title="Heart disease",
    target="num",
    positive_label="num > 0 (heart disease recorded)",
    negative_label="num = 0 (no heart disease recorded)",
    dataset="UCI Cleveland Heart Disease (303 records)",
    icon="❤️",
    summary="Thirteen clinical and exercise-test attributes from the UCI Cleveland dataset.",
    features=[
        Feature("age", "Age (years)", min=18, max=100, default=54, step=1, unit="years",
                help="The Cleveland records cover ages 29 to 77."),
        Feature("sex", "Sex", kind="select", default=1, options={1: "Male", 0: "Female"}),
        Feature("cp", "Chest pain type", kind="select", default=4,
                options={1: "Typical angina", 2: "Atypical angina", 3: "Non-anginal pain", 4: "Asymptomatic"},
                help="The kind of chest pain recorded for the patient."),
        Feature("trestbps", "Resting blood pressure (mm Hg)", min=80, max=220, default=130, step=1, unit="mm Hg",
                help="Resting systolic blood pressure on admission."),
        Feature("chol", "Serum cholesterol (mg/dL)", min=100, max=600, default=240, step=1, unit="mg/dL",
                help="Total serum cholesterol."),
        Feature("fbs", "Fasting blood sugar > 120 mg/dL", kind="select", default=0, options={0: "No", 1: "Yes"},
                help="Whether fasting blood sugar was above 120 mg/dL."),
        Feature("restecg", "Resting ECG", kind="select", default=0,
                options={0: "Normal", 1: "ST-T wave abnormality", 2: "Left ventricular hypertrophy"},
                help="Resting electrocardiogram result."),
        Feature("thalach", "Maximum heart rate achieved (beats/min)", min=60, max=220, default=150, step=1, unit="bpm",
                help="Highest heart rate reached during the exercise test."),
        Feature("exang", "Exercise-induced angina", kind="select", default=0, options={0: "No", 1: "Yes"},
                help="Whether exercise brought on chest pain."),
        Feature("oldpeak", "ST depression, oldpeak (mm)", min=0.0, max=7.0, default=1.0, step=0.1, unit="mm",
                help="ST-segment depression induced by exercise relative to rest."),
        Feature("slope", "Slope of peak exercise ST segment", kind="select", default=2,
                options={1: "Upsloping", 2: "Flat", 3: "Downsloping"},
                help="Shape of the ST segment at peak exercise."),
        Feature("ca", "Major vessels coloured by fluoroscopy (0-3)", kind="select", default=0,
                options={0: "0", 1: "1", 2: "2", 3: "3"},
                help="Number of major vessels seen on fluoroscopy."),
        Feature("thal", "Thalassemia (thal)", kind="select", default=3,
                options={3: "Normal", 6: "Fixed defect", 7: "Reversible defect"},
                help="Thallium stress-test result."),
    ],
    groups=[
        ("Patient", ["age", "sex"]),
        ("Symptoms and resting tests", ["cp", "trestbps", "chol", "fbs", "restecg"]),
        ("Exercise test and imaging", ["thalach", "exang", "oldpeak", "slope", "ca", "thal"]),
    ],
    caveat="Binary target groups num 1-4 as 'disease present'. 303 records from one centre, collected in the 1980s.",
)

_lung_symptoms = [
    ("SMOKING", "Smoking"), ("YELLOW_FINGERS", "Yellow fingers"), ("ANXIETY", "Anxiety"),
    ("PEER_PRESSURE", "Peer pressure"), ("CHRONIC DISEASE", "Chronic disease"), ("FATIGUE", "Fatigue"),
    ("ALLERGY", "Allergy"), ("WHEEZING", "Wheezing"), ("ALCOHOL CONSUMING", "Alcohol consuming"),
    ("COUGHING", "Coughing"), ("SHORTNESS OF BREATH", "Shortness of breath"),
    ("SWALLOWING DIFFICULTY", "Swallowing difficulty"), ("CHEST PAIN", "Chest pain"),
]
_LIFESTYLE = {"SMOKING", "YELLOW_FINGERS", "ANXIETY", "PEER_PRESSURE", "CHRONIC DISEASE", "ALCOHOL CONSUMING"}

LUNG = Task(
    key="lung",
    title="Lung cancer (survey label)",
    target="LUNG_CANCER",
    positive_label="LUNG_CANCER = YES (survey label)",
    negative_label="LUNG_CANCER = NO (survey label)",
    dataset="Kaggle lung cancer survey dataset (exact version to be confirmed)",
    icon="🫁",
    summary="Self-reported symptoms and lifestyle answers from a Kaggle survey dataset.",
    features=[
        # The training pipeline one-hot encodes GENDER from the file's raw "M"/"F" values.
        Feature("GENDER", "Gender", kind="select", default="M", options={"M": "Male", "F": "Female"}),
        Feature("AGE", "Age (years)", min=18, max=100, default=60, step=1, unit="years",
                help="Age of the survey respondent."),
        *[Feature(col, label, kind="select", default=1, options=YES_NO_12,
                  help="Answer as recorded in the survey: Yes or No.") for col, label in _lung_symptoms],
    ],
    groups=[
        ("Respondent", ["GENDER", "AGE"]),
        ("Lifestyle and history", [c for c, _ in _lung_symptoms if c in _LIFESTYLE]),
        ("Symptoms", [c for c, _ in _lung_symptoms if c not in _LIFESTYLE]),
    ],
    caveat=("Self-reported symptoms and lifestyle answers. The model predicts this dataset's recorded "
            "LUNG_CANCER label only. It does not diagnose lung cancer or estimate clinical cancer risk."),
)

TASKS: dict[str, Task] = {t.key: t for t in (DIABETES, HEART, LUNG)}


def _is_bool(value) -> bool:
    return isinstance(value, bool)


def validate_inputs(task_key: str, raw_inputs: dict) -> dict:
    """Validate and normalize prediction inputs on the server side against the task schema.

    Rejects missing fields, unexpected fields, booleans masquerading as ints,
    NaN/Inf, out-of-range numbers, and invalid categories.
    """
    if task_key not in TASKS:
        raise ValueError(f"Unknown prediction module: {task_key!r}")
    if not isinstance(raw_inputs, dict):
        raise ValueError("Inputs must be provided as a key-value mapping.")

    task = TASKS[task_key]
    expected = set(task.feature_names)
    provided = set(raw_inputs.keys())
    missing = [name for name in task.feature_names if name not in raw_inputs]
    if missing:
        raise ValueError(f"Missing required input fields: {', '.join(missing)}")
    extra = sorted(provided - expected)
    if extra:
        raise ValueError(f"Unexpected input fields: {', '.join(extra)}")

    cleaned: dict = {}
    for feat in task.features:
        val = raw_inputs[feat.name]
        if val is None or _is_bool(val):
            raise ValueError(f"Invalid value for '{feat.label}'.")

        if feat.kind == "select":
            matched = None
            for opt_key in feat.options:
                if type(opt_key) is str:
                    if isinstance(val, str) and val.strip().upper() == opt_key.upper():
                        matched = opt_key
                        break
                else:
                    if isinstance(val, (int, float)) and not _is_bool(val):
                        if math.isfinite(float(val)) and float(val) == float(opt_key):
                            matched = opt_key
                            break
                    elif isinstance(val, str):
                        try:
                            parsed = float(val.strip())
                        except ValueError:
                            parsed = None
                        if parsed is not None and math.isfinite(parsed) and parsed == float(opt_key):
                            matched = opt_key
                            break
            if matched is None:
                allowed = ", ".join(str(k) for k in feat.options)
                raise ValueError(f"Invalid selection for '{feat.label}'. Allowed values: {allowed}.")
            cleaned[feat.name] = matched
        else:
            if isinstance(val, str):
                try:
                    num = float(val.strip())
                except ValueError as exc:
                    raise ValueError(f"'{feat.label}' must be a valid number.") from exc
            elif isinstance(val, (int, float)):
                num = float(val)
            else:
                raise ValueError(f"'{feat.label}' must be a valid number.")

            if not math.isfinite(num):
                raise ValueError(f"'{feat.label}' cannot be NaN or infinity.")
            if feat.min is not None and num < float(feat.min):
                raise ValueError(f"'{feat.label}' must be at least {feat.min}.")
            if feat.max is not None and num > float(feat.max):
                raise ValueError(f"'{feat.label}' must be at most {feat.max}.")

            is_int_field = isinstance(feat.step, int) and (feat.min is None or isinstance(feat.min, int))
            if is_int_field:
                if not num.is_integer():
                    raise ValueError(f"'{feat.label}' must be a whole number.")
                cleaned[feat.name] = int(num)
            else:
                cleaned[feat.name] = float(num)

    return cleaned
