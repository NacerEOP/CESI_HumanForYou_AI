# Raccordement à HumanForYouAssistant

La branche `Nacer` examinée utilise React, TypeScript et Vite. `App.tsx` affiche
un bouton d'envoi et `TextareaDemo`, mais aucun appel backend n'y était présent
au moment de la préparation du kit. Les fichiers de ta branche restent intacts.

## 1. Client à copier

Copier **`frontend/api.ts`** vers
**`HumanForYouAssistant/src/lib/humanforyou-api.ts`**. Ce client utilise `fetch`
natif ; aucune dépendance JavaScript supplémentaire n'est nécessaire.

Dans ton `vite.config.ts`, conserver tes plugins/alias actuels et ajouter :

```ts
server: {
  proxy: {
    "/api": {
      target: "http://127.0.0.1:8080",
      changeOrigin: true,
    },
  },
},
```

Si `server` existe déjà, ajouter seulement `proxy`. Le navigateur appelle alors
`/api/chat` sur Vite, qui transmet au backend. Ne pas appeler Ollama depuis le
navigateur. Pour une démo directe sans proxy, le client accepte aussi
`createHumanForYouClient("http://127.0.0.1:8080/api")`, avec CORS configuré.

## 2. Logique de conversation à reprendre dans ton composant

Cet exemple montre les états et l'appel ; tu peux conserver ton Layout, Navbar,
bouton shadcn et tes composants de conversation. Le `textarea` natif illustre les
props contrôlées à transmettre si tu adaptes `TextareaDemo`.

```tsx
import { useState } from "react";
import { ApiError, createHumanForYouClient } from "@/lib/humanforyou-api";
import type { ChatMessage, ConfirmedProfile, Prediction } from "@/lib/humanforyou-api";

const api = createHumanForYouClient();

export function ChatExample() {
  const [message, setMessage] = useState("");
  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [prediction, setPrediction] = useState<Prediction | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  // Renseigner seulement depuis TON formulaire confirmé, jamais depuis une sortie LLM.
  const [profile] = useState<ConfirmedProfile | undefined>(undefined);

  async function send() {
    if (!message.trim() || busy) return;
    const text = message.trim();
    setBusy(true); setError(""); setPrediction(null);
    try {
      const result = await api.chat({ message: text, history: messages.slice(-20), profile });
      setMessages(old => [...old, { role: "user", content: text },
        { role: "assistant", content: result.answer }]);
      setPrediction(result.prediction); setMessage("");
    } catch (e) {
      setError(e instanceof Error ? e.message : "Erreur réseau");
      if (e instanceof ApiError) setPrediction(e.prediction);
    } finally { setBusy(false); }
  }

  return <section>
    {messages.map((item, i) => <p key={i}><b>{item.role} :</b> {item.content}</p>)}
    {prediction && <pre>{JSON.stringify(prediction, null, 2)}</pre>}
    <textarea value={message} onChange={e => setMessage(e.target.value)} />
    <button onClick={send} disabled={busy || !message.trim()}>
      {busy ? "Ollama répond…" : "Envoyer"}
    </button>
    {error && <p role="alert">{error}</p>}
  </section>;
}
```

L'exemple démarre en conversation générale. Pour une simulation, ajouter un
formulaire fondé sur `api.schema()`, puis construire le `ConfirmedProfile` lors de
sa confirmation explicite. `frontend/demo.html` fournit un exemple complet avec un
profil JSON, chargement d'exemples A/C, confirmation et affichage séparé du score.

Les valeurs nominales connues figurent dans `field_metadata.known_categories` ;
les notes dans `allowed_values`, les unités dans `unit`. Les clés de formulaire
restent exactement celles du modèle. Toute modification du formulaire doit annuler
la confirmation précédente. Ne pas inclure d'identifiant, de cible ou d'attribut
personnel. Ne pas supposer qu'une absence de réponse signifie zéro.

## 3. Historique et affichage

L'historique reste côté frontend ; le backend n'en conserve pas. Il accepte vingt
messages au plus et 40 000 caractères au total. Prévoir un bouton pour effacer la
conversation. Le client gère délai dépassé et erreurs 422/503. Éviter de journaliser
le formulaire, l'historique ou les scores individuels dans la console.

Afficher les probabilités depuis `result.prediction.probability_attrition`, et le
seuil depuis `result.prediction.threshold`. Ne pas extraire des nombres du texte
Ollama. Rendre le texte en tant que chaîne React ; ne pas exécuter du HTML généré.
Sans `prediction`, indiquer qu'aucune simulation n'a été exécutée.

Le client TypeScript a été vérifié avec TypeScript 6.0.2 et appelé contre le backend
HTTP de test. Le composant ci-dessus est un exemple d'adaptation ; le build et le
visuel de ton application complète doivent être vérifiés après son insertion.
