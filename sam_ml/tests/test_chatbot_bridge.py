import json

import pytest

from chatbot.bridge import SYSTEM_INSTRUCTIONS, dispatch_tool_call, tool_definitions
from runtime.predictor import ROOT, InputError, contract


def features(model='A'):
    return json.loads((ROOT / f'examples/request_{model}.json').read_text(encoding='utf-8'))['features']


def test_tool_schemas_match_actual_pipeline_features():
    tools = tool_definitions()
    for tool, model in zip(tools, ['A', 'C']):
        schema = tool['function']['parameters']
        assert schema['required'] == contract()['models'][model]['features']
        assert set(schema['properties']) == set(schema['required'])
        assert schema['additionalProperties'] is False
    assert tools[1]['function']['parameters']['properties']['AverageDailyHours']['type'] == 'number'
    assert json.loads((ROOT / 'chatbot/tools.json').read_text(encoding='utf-8')) == tools
    assert (ROOT / 'chatbot/SYSTEM_PROMPT.txt').read_text(encoding='utf-8') == SYSTEM_INSTRUCTIONS


@pytest.mark.parametrize('model', ['A', 'C'])
def test_tool_dispatches_exact_features_without_llm_dependency(model):
    args = features(model)
    expected = {'probability_attrition': 0.2, 'threshold': 0.3, 'prediction': 0}
    calls = []
    def fake_caller(**kwargs):
        calls.append(kwargs)
        return expected
    result = dispatch_tool_call('predict_attrition_' + model.lower(), json.dumps(args), caller=fake_caller)
    assert result is expected
    assert calls == [{'features': args, 'model': model}]


@pytest.mark.parametrize('name,args', [
    ('exec', {}), ('predict_attrition_a', '{invalid'),
    ('predict_attrition_a', {'employee_id': 1}),
])
def test_unsafe_or_invalid_tool_never_calls_service(name, args):
    def forbidden(**kwargs):
        pytest.fail('Invalid tool must not reach ML API')
    with pytest.raises(InputError):
        dispatch_tool_call(name, args, caller=forbidden)


def test_service_failure_is_not_replaced_with_invented_prediction():
    def unavailable(**kwargs):
        raise ConnectionError('ML offline')
    with pytest.raises(ConnectionError):
        dispatch_tool_call('predict_attrition_a', features(), caller=unavailable)
