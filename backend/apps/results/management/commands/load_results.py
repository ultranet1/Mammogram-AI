import csv
import math

from django.conf import settings
from django.core.management.base import BaseCommand

from apps.results.models import ResultTable

TABLES = [
    ("classification", "Locked-test classification, ResNet-50",
     "13_Summary_Figures/Table_2_resnet_locked_test_classification.csv", None),
    ("localisation", "Locked-test localisation, ResNet-50 (all cases)", "06_ROI_Attention/localisation_test.csv", ("subset", "all")),
    ("backbones", "Effect of ROI attention by backbone", "13_Summary_Figures/Table_4_backbone_roi_attention_effect.csv", None),
    ("multimodal", "Multimodal ablation, locked test", "07_Multimodal/ablation_table.csv", None),
]


def _cell(value: str):
    try:
        number = float(value)
    except ValueError:
        return value
    return None if math.isnan(number) else number


class Command(BaseCommand):
    help = "Load the project result tables from RESULTS_DIR into the database."

    def handle(self, *args, **opts):
        loaded = 0
        for position, (slug, title, rel, row_filter) in enumerate(TABLES):
            path = settings.RESULTS_DIR / rel
            if not path.is_file():
                self.stderr.write(f"Missing {path}")
                continue
            with path.open(newline="", encoding="utf-8") as fh:
                reader = csv.reader(fh)
                columns, rows = next(reader), list(reader)
            if row_filter:
                col, keep = row_filter
                idx = columns.index(col)
                rows = [[v for i, v in enumerate(r) if i != idx] for r in rows if r[idx] == keep]
                columns = [c for i, c in enumerate(columns) if i != idx]
            ResultTable.objects.update_or_create(slug=slug, defaults={
                "title": title, "source": f"results/{rel}", "columns": columns,
                "rows": [[_cell(v) for v in r] for r in rows], "position": position})
            loaded += 1
        self.stdout.write(f"Loaded {loaded} result tables")
