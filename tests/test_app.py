import unittest

from streamlit.testing.v1 import AppTest

from summary import ROOT


class Dashboard(unittest.TestCase):
    def test_research_views(self):
        app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=90).run()
        for page in ["Portfolio", "Markets", "Allocation", "Model lab", "Risk"]:
            app.sidebar.radio[0].set_value(page).run()
            self.assertFalse(app.exception)
            if page == "Portfolio":
                self.assertEqual(app.metric[0].value, "$16,069")
            if page == "Model lab":
                self.assertEqual(app.dataframe[0].value.loc["Decision tree", "Orders"], 109)
