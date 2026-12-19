import { Button } from "./ui/button"
import { SidebarTrigger } from "@/components/ui/sidebar"
import type { AuthUser } from "@/lib/api"
import { MenubarDemo } from "./MenuBar"

export type AppView = "chat" | "hr"

interface NavbarProps {
  user: AuthUser
  view: AppView
  modelName: string
  onViewChange: (view: AppView) => void
  onNewChat: () => void
  onLogout: () => void
}

export default function Navbar({
  user,
  view,
  modelName,
  onViewChange,
  onNewChat,
  onLogout,
}: NavbarProps) {
  const canUseHr = user.role === "hr" || user.role === "admin"

  return (
    <header className="flex min-h-14 w-full items-center gap-2 border-b bg-background px-3 py-2 sm:gap-4 sm:px-5">
      <SidebarTrigger aria-label="Toggle conversation history" />
      <MenubarDemo user={user} onNewChat={onNewChat} onLogout={onLogout} />
      <div className="hidden min-w-0 flex-1 sm:block">
        <p className="truncate text-sm font-medium">
          {view === "hr" ? "HR scenario explorer" : "HumanForYou Assistant"}
        </p>
        <p className="truncate text-xs text-muted-foreground">
          Local model · {modelName}
        </p>
      </div>
      <nav className="flex items-center gap-1" aria-label="Assistant tools">
        <Button
          type="button"
          variant={view === "chat" ? "secondary" : "ghost"}
          onClick={() => onViewChange("chat")}
        >
          Chat
        </Button>
        {canUseHr && (
          <Button
            type="button"
            variant={view === "hr" ? "secondary" : "ghost"}
            onClick={() => onViewChange("hr")}
          >
            HR scenario
          </Button>
        )}
        {view === "chat" && (
          <Button
            type="button"
            variant="outline"
            className="hidden sm:inline-flex"
            onClick={onNewChat}
          >
            New chat
          </Button>
        )}
      </nav>
      <div className="ml-auto flex items-center border-l pl-2 sm:pl-4">
        <div className="hidden max-w-36 sm:block">
          <p className="truncate text-xs font-medium">{user.display_name}</p>
          <p className="text-xs capitalize text-muted-foreground">{user.role}</p>
        </div>
      </div>
    </header>
  )
}
