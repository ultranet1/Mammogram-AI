from django.db import models


class ResultTable(models.Model):
    """A project table loaded from results/*.csv by `load_results`."""

    slug = models.SlugField(unique=True)
    title = models.CharField(max_length=200)
    source = models.CharField(max_length=300)
    columns = models.JSONField()
    rows = models.JSONField()
    position = models.PositiveSmallIntegerField(default=0)

    class Meta:
        ordering = ["position"]

    def __str__(self):
        return self.title
