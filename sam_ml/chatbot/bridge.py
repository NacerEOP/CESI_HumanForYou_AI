"""Connect LLM function calls to the frozen ML HTTP service, without a new LLM dependency."""
import json

from development_protocol import ORDINAL_DOMAINS
from examples.client import predict
from runtime.predictor import InputError, contract, prepare_request

NAMES = {'predict_attrition_a': 'A', 'predict_attrition_c': 'C'}
SYSTEM_INSTRUCTIONS = """Tu assistes une démonstration académique HumanForYou sur données synthétiques.
Pour une simulation chiffrée, utilise exclusivement les outils predict_attrition_a/c.
Demande les informations absentes ; n'invente aucune caractéristique ni présence.
Choisis A si la durée moyenne de présence observée n'est pas disponible.
Les champs null autorisés sont traités par les imputeurs déjà appris.
Le résultat est un score de modèle, pas une certitude ni une explication causale.
Reproduis exactement le score et le seuil renvoyés. Ne calcule pas un nouveau seuil.
Ne demande ni nom, ni identifiant, ni genre, ni âge, ni statut matrimonial.
Une erreur d'outil signifie que la simulation est indisponible, pas un résultat négatif.
Ne recommande aucune décision individuelle de recrutement, sanction ou licenciement.
"""


def tool_definitions():
    """JSON-schema function definitions; adapt the envelope to the chosen LLM server."""
    result = []
    for name, model in NAMES.items():
        spec = contract()['models'][model]
        properties = {}
        for feature in spec['features']:
            dtype = spec['dtypes'][feature]
            kind = {'string': 'string', 'Int64': 'integer', 'Float64': 'number'}[dtype]
            nullable = feature != 'AverageDailyHours'
            item = {'type': [kind, 'null'] if nullable else kind}
            if feature in ORDINAL_DOMAINS:
                item['enum'] = ORDINAL_DOMAINS[feature] + ([None] if nullable else [])
            if dtype == 'string':
                item.update(minLength=1, maxLength=200)
            else:
                item['minimum'] = 0
            if feature in {'monthly_income', 'AverageDailyHours'}:
                item.pop('minimum', None)
                item['exclusiveMinimum'] = 0
            if feature == 'AverageDailyHours':
                item['maximum'] = 24
                item['description'] = 'Observed mean valid presence in decimal hours; never invented.'
            properties[feature] = item
        result.append({'type': 'function', 'function': {
            'name': name,
            'description': f'Academic attrition simulation using frozen model {model}; not an HR decision.',
            'parameters': {'type': 'object', 'properties': properties,
                           'required': spec['features'], 'additionalProperties': False},
        }})
    return result


def dispatch_tool_call(name, arguments, *, caller=predict):
    """Only whitelisted functions, validated arguments; never eval/exec generated code.

    Invoke from an authenticated backend after the user chooses a simulation.
    Exceptions must be handled by that backend; do not ask the LLM to invent a score.
    """
    if not isinstance(name, str) or name not in NAMES:
        raise InputError('Unknown tool')
    if isinstance(arguments, str):
        if len(arguments.encode('utf-8')) > 65536:
            raise InputError('Tool arguments too large')
        try:
            arguments = json.loads(arguments)
        except (ValueError, UnicodeError) as exc:
            raise InputError('Invalid tool JSON') from exc
    payload = {'model': NAMES[name], 'features': arguments}
    prepare_request(payload, contract())
    return caller(features=arguments, model=NAMES[name])
