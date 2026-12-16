"""Generate fictional requests, UI field metadata and OpenAPI from frozen models."""
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from development_protocol import ORDINAL_DOMAINS
from runtime.predictor import Predictor

LABELS = {
    'business_travel': ('Déplacements professionnels', 'catégorie'),
    'department': ('Département', 'catégorie'),
    'distance_from_home': ('Distance domicile-travail', 'unité du jeu CESI, sans conversion présumée'),
    'education': ('Niveau d’études', 'code ordinal 1 à 5'),
    'education_field': ('Domaine d’études', 'catégorie'),
    'job_level': ('Niveau hiérarchique', 'code ordinal 1 à 5'),
    'job_role': ('Métier', 'catégorie'),
    'monthly_income': ('Revenu mensuel', 'INR par mois'),
    'num_companies_worked': ('Nombre d’entreprises précédentes selon le sujet', 'nombre entier'),
    'percent_salary_hike': ('Augmentation salariale en 2015', 'pourcentage, exemple 12 pour 12 %'),
    'stock_option_level': ('Niveau de stock-options', 'code ordinal 0 à 3'),
    'total_working_years': ('Expérience professionnelle selon le sujet', 'années'),
    'training_times_last_year': ('Formation en 2015', 'jours selon CESI ; nom ambigu, ne pas convertir en occurrences'),
    'years_at_company': ('Ancienneté dans l’entreprise', 'années'),
    'years_since_last_promotion': ('Dernière évolution individuelle', 'années ; CESI décrit une augmentation, le nom évoque une promotion'),
    'years_with_current_manager': ('Ancienneté avec le manager actuel', 'années'),
    'job_involvement': ('Implication évaluée par le manager', 'note 1 à 4'),
    'performance_rating': ('Performance évaluée par le manager', 'note 1 à 4'),
    'environment_satisfaction': ('Satisfaction envers l’environnement', 'note 1 à 4'),
    'job_satisfaction': ('Satisfaction au travail', 'note 1 à 4'),
    'work_life_balance': ('Équilibre vie professionnelle/personnelle', 'note 1 à 4'),
    'AverageDailyHours': ('Présence journalière moyenne observée', 'heures décimales, exemple 8.5 pour 8 h 30'),
}


def write(relative, data):
    (ROOT/relative).write_text(json.dumps(data, ensure_ascii=False, indent=2)+'\n', encoding='utf-8', newline='\n')


def main():
    predictor = Predictor()
    spec = predictor.spec
    # Hash checked by Predictor before reading metadata from the trusted model.
    pipeline = predictor._load('A')
    pre = pipeline.named_steps['preprocess']
    nominal_columns = next(cols for name, _, cols in pre.transformers_ if name == 'nominal')
    encoder = pre.named_transformers_['nominal'].named_steps['encoder']
    categories = {c: v.tolist() for c, v in zip(nominal_columns, encoder.categories_)}
    fields = {}
    for name, dtype in spec['models']['C']['dtypes'].items():
        label, unit = LABELS[name]
        fields[name] = {'label': label, 'unit': unit, 'dtype': dtype,
                        'nullable': name != 'AverageDailyHours'}
        if name in categories:
            fields[name]['known_categories'] = categories[name]
            fields[name]['unknown_category_policy'] = 'accepted by frozen encoder; interpretation limited'
        if name in ORDINAL_DOMAINS:
            fields[name]['allowed_values'] = ORDINAL_DOMAINS[name]
    write('integration/feature_schema.json', fields)
    tools = json.loads((ROOT/'chatbot/tools.json').read_text(encoding='utf-8'))
    components = {}
    examples = {}
    for model, tool in zip(['A', 'C'], tools):
        request = json.loads((ROOT/f'examples/request_{model}.json').read_text(encoding='utf-8'))
        profile = {**request, 'confirmed': True}
        examples[model] = profile
        write(f'examples/profile_{model}.json', profile)
        write(f'examples/chat_simulation_{model}.json', {
            'message': 'Explique le score de ce profil entièrement fictif.', 'history': [], 'profile': profile})
        components['Profile'+model] = {'type': 'object', 'additionalProperties': False,
            'required': ['model','features','confirmed'], 'properties': {
                'model': {'const': model}, 'features': tool['function']['parameters'],
                'confirmed': {'const': True, 'description': 'Explicit confirmation by the user, never inferred from LLM output.'}}}
    write('examples/chat_general.json', {'message': 'Présente les limites de cette démonstration HumanForYou.', 'history': []})
    profile_schema = {'oneOf': [{'$ref': '#/components/schemas/ProfileA'}, {'$ref': '#/components/schemas/ProfileC'}]}
    components['ChatRequest'] = {'type': 'object', 'additionalProperties': False, 'required': ['message'], 'properties': {
        'message': {'type':'string','minLength':1,'maxLength':4000},
        'history': {'type':'array','maxItems':20,'items': {'type':'object','additionalProperties':False,
            'required':['role','content'],'properties':{'role':{'enum':['user','assistant']},'content':{'type':'string','maxLength':8000}}}},
        'profile': profile_schema}}
    components['Prediction'] = {'type':'object','required':['model','probability_attrition','threshold','prediction','model_sha256','status'],
        'properties': {'model':{'enum':['A','C']},'probability_attrition':{'type':'number','minimum':0,'maximum':1},
            'threshold':{'type':'number','minimum':0,'maximum':1},'prediction':{'type':'integer','enum':[0,1]},
            'model_sha256':{'type':'string','pattern':'^[a-f0-9]{64}$'},'version':{'type':'string'},
            'status':{'const':'academic_development_only'}}}
    json_response = lambda schema: {'description':'JSON response','content':{'application/json':{'schema':schema}}}
    error = json_response({'type':'object','properties':{'error':{'type':'string'},'message':{'type':'string'},
        'prediction':{'oneOf':[{'$ref':'#/components/schemas/Prediction'},{'type':'null'}]}}})
    paths = {name:{'get':{'responses':{'200':json_response({'type':'object'})}}}
             for name in ['/api/health','/api/schema','/api/examples/A','/api/examples/C']}
    paths['/api/predict'] = {'post':{'description':'Confirmed structured profile -> frozen ML, no LLM call.',
        'requestBody':{'required':True,'content':{'application/json':{'schema':profile_schema,'example':examples['A']}}},
        'responses':{'200':json_response({'type':'object','properties':{'prediction':{'$ref':'#/components/schemas/Prediction'}}}),
                     '422':error,'503':error}}}
    paths['/api/chat'] = {'post':{'description':'Local Ollama chat; an optional confirmed profile triggers ML before explanation.',
        'requestBody':{'required':True,'content':{'application/json':{'schema':{'$ref':'#/components/schemas/ChatRequest'}}}},
        'responses':{'200':json_response({'type':'object','properties':{'answer':{'type':'string'},
            'prediction':{'oneOf':[{'$ref':'#/components/schemas/Prediction'},{'type':'null'}]},
            'response_source':{'const':'ollama'},'notice':{'type':'string'}}}),'422':error,'503':error}}}
    write('integration/openapi.json', {'openapi':'3.1.0',
        'info':{'title':'HumanForYou local backend for Nacer','version':'1.0.0'},
        'servers':[{'url':'http://127.0.0.1:8080'}], 'paths':paths,'components':{'schemas':components}})
    print('Fictional chat requests, training-category metadata and OpenAPI written; no training or employee data read.')


if __name__ == '__main__':
    main()
