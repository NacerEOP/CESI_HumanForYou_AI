import type { ChatSummary } from "@/lib/api"

interface HistoryProps {
  chats: ChatSummary[]
  activeChatId: string | null
  isLoading: boolean
  onSelect: (id: string) => void
}

export default function History({
  chats,
  activeChatId,
  isLoading,
  onSelect,
}: HistoryProps) {
  if (isLoading) {
    return (
      <p className="px-3 py-4 text-sm text-muted-foreground">
        Loading conversations...
      </p>
    )
  }

  if (chats.length === 0) {
    return (
      <p className="px-3 py-4 text-sm text-muted-foreground">
        Your conversations will appear here.
      </p>
    )
  }

  return (
    <nav aria-label="Recent conversations">
      <ul className="space-y-1">
        {chats.map((chat) => (
          <li key={chat.id}>
            <button
              type="button"
              aria-current={activeChatId === chat.id ? "page" : undefined}
              onClick={() => onSelect(chat.id)}
              className={`w-full truncate rounded-md px-3 py-2 text-left text-sm transition-colors hover:bg-sidebar-accent ${
                activeChatId === chat.id
                  ? "bg-sidebar-accent font-medium text-sidebar-accent-foreground"
                  : "text-sidebar-foreground/80"
              }`}
              title={chat.title}
            >
              {chat.title || "New conversation"}
            </button>
          </li>
        ))}
      </ul>
    </nav>
  )
}
