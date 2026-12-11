import runpy
import sys
from pathlib import Path

import pytest


plt = pytest.importorskip("matplotlib.pyplot")
pytest.importorskip("seaborn")


PLOT_SCRIPT = Path(__file__).resolve().parents[1] / "outputs" / "plot.py"


@pytest.fixture
def run_plot(monkeypatch):
    plt.switch_backend("Agg")
    monkeypatch.setattr(plt, "show", lambda: None)

    def run(csv_file, *options):
        monkeypatch.setattr(sys, "argv", [str(PLOT_SCRIPT), "-f", str(csv_file), *options])
        runpy.run_path(str(PLOT_SCRIPT), run_name="__main__")

    yield run
    plt.close("all")


@pytest.mark.parametrize(
    ("separator", "options"),
    [(",", ()), (";", ()), (";", ("-sep", ";"))],
)
def test_plot_reads_csv_and_groups_only_the_selected_metric(tmp_path, run_plot, separator, options):
    csv_file = tmp_path / "metrics.csv"
    rows = [
        ("step", "system_total_waiting_time", "label"),
        ("0", "10", "junction a"),
        ("0", "20", "junction b"),
        ("5", "30", "junction a"),
    ]
    csv_file.write_text("\n".join(separator.join(row) for row in rows), encoding="utf-8")

    run_plot(csv_file, *options)

    (line,) = plt.gca().lines
    assert list(line.get_xdata()) == [0, 5]
    assert list(line.get_ydata()) == [15, 30]


def test_plot_reports_available_columns_when_a_metric_is_missing(tmp_path, run_plot, capsys):
    csv_file = tmp_path / "metrics.csv"
    csv_file.write_text("step;system_mean_speed\n0;10\n5;12\n", encoding="utf-8")

    with pytest.raises(SystemExit) as error:
        run_plot(csv_file)

    assert error.value.code == 2
    message = capsys.readouterr().err
    assert "system_total_waiting_time" in message
    assert "system_mean_speed" in message
