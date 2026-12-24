"""The SolidWorks adapter must leave the user's settings as they were. Runs without SolidWorks."""

import pytest

from morphe.adapters.solidworks import adapter as sw


class FakeApp:
    def __init__(self, readable=True):
        self.toggles, self.changed, self.readable = {8: True, 10: True, 78: True, 108: True}, [], readable

    def GetUserPreferenceToggle(self, index):
        if not self.readable:
            raise OSError("not available")
        return self.toggles[index]

    def SetUserPreferenceToggle(self, index, value):
        self.toggles[index] = value
        self.changed.append(index)


def adapter(app):
    a = object.__new__(sw.SolidWorksAdapter)
    a._app = app
    return a


def test_dialog_is_off_only_while_a_dimension_is_added():
    app = FakeApp()
    during = adapter(app)._add_dimension_constraint(lambda: dict(app.toggles))
    print("during:", during, "after:", app.toggles, "changed:", app.changed)
    assert during == {8: True, 10: False, 78: True, 108: True}
    assert app.toggles == {8: True, 10: True, 78: True, 108: True}


def test_setting_is_restored_after_an_error():
    app = FakeApp()

    def fail():
        raise ValueError("no such edge")

    with pytest.raises(ValueError):
        adapter(app)._add_dimension_constraint(fail)
    assert app.toggles[10] is True


def test_a_setting_that_cannot_be_read_is_not_changed():
    app = FakeApp(readable=False)
    assert adapter(app)._add_dimension_constraint(lambda: True) is True
    assert app.changed == []
