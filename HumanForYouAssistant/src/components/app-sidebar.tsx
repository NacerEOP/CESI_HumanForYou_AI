import {
  Sidebar,
  SidebarContent,
  SidebarFooter,
  SidebarHeader,
} from "@/components/ui/sidebar"
import { Button } from "@/components/ui/button"
import { PlusIcon } from "@phosphor-icons/react"
import type { ChatSummary } from "@/lib/api"
import History from "./History"

export interface AppSidebarProps {
  chats: ChatSummary[]
  activeChatId: string | null
  isLoading: boolean
  onNewChat: () => void
  onSelectChat: (id: string) => void
}

export function AppSidebar({
  chats,
  activeChatId,
  isLoading,
  onNewChat,
  onSelectChat,
}: AppSidebarProps) {
  return (
    <Sidebar className="fixed">
      <SidebarHeader className="gap-4 p-4">
        <div>
          <p className="font-['LogoFont'] text-lg text-[#4a7148]">
            HumanForYou
          </p>
          <p className="text-xs text-muted-foreground">Company assistant</p>
        </div>
        <Button
          type="button"
          variant="outline"
          className="w-full justify-start gap-2"
          onClick={onNewChat}
        >
          <PlusIcon weight="bold" />
          New chat
        </Button>
      </SidebarHeader>
      <SidebarContent className="px-3">
        <p className="px-3 pb-2 pt-3 text-xs font-semibold tracking-wide text-muted-foreground">
          RECENT
        </p>
        <History
          chats={chats}
          activeChatId={activeChatId}
          isLoading={isLoading}
          onSelect={onSelectChat}
        />
      </SidebarContent>
      <SidebarFooter className="p-4">
        <p className="text-xs text-muted-foreground">
          Conversations are saved to your local company backend.
        </p>
      </SidebarFooter>
    </Sidebar>
  )
}
