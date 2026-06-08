# Manual UI Testing Checklist

Please perform the following manual tests on the Streamlit UI to ensure everything works as expected before deployment.

- [ ] **Upload valid CSV** → see fleet dashboard update
  - Action: Upload a valid subset of the NASA C-MAPSS dataset.
  - Expected: Sidebar shows "File processed successfully!" and the quick fleet overview updates.

- [ ] **Upload invalid file** → see error message
  - Action: Upload an empty CSV or a CSV missing `engine_id` and `cycle` columns.
  - Expected: Sidebar shows a red error message "Validation failed: Missing required columns...".

- [ ] **Select engine with Critical risk** → verify red badge
  - Action: Navigate to the Dashboard or Engine Explorer and select an engine with a score < 40.
  - Expected: The risk badge is red, and the risk level shows "Critical".

- [ ] **Generate AI report** → verify Groq response loads
  - Action: Navigate to the AI Maintenance Advisor page, select an engine, and click "Generate Diagnostic Report".
  - Expected: A streaming markdown response is generated from the Groq API detailing the root cause and recommendations.

- [ ] **SHAP waterfall renders for engine index 0**
  - Action: Navigate to the Explainability Center.
  - Expected: The SHAP Waterfall Plot renders correctly for the selected engine.

- [ ] **App loads with no uploaded file (uses NASA default)**
  - Action: Start the app without uploading any file.
  - Expected: The app automatically loads `data/raw/train_FD001.txt` and populates the fleet summary.

- [ ] **All 5 pages navigate without errors**
  - Action: Click through all pages in the sidebar navigation.
  - Expected: No Python stack traces or missing variables are encountered on any page.
