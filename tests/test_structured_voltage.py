import numpy as np
from pce_powerflow.structured_voltage import select_critical_nodes, overvoltage_metrics


def test_training_only_selection_includes_ties():
    train=np.array([[3.,2.,3.,1.],[1.,4.,2.,0.]])
    np.testing.assert_array_equal(select_critical_nodes(train),[0,1,2])


def test_paired_event_metrics():
    truth=np.array([252.,254.,254.,252.])
    pred=np.array([254.,252.,254.,252.])
    m=overvoltage_metrics(truth,pred)
    assert m["reference_risk_pct"]==50
    assert m["predicted_risk_pct"]==50
    assert m["missed_pct"]==25
    assert m["false_alarm_pct"]==25
    assert m["recall_pct"]==50
