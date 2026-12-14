import {
  Sidebar,
  SidebarContent,
  SidebarFooter,
  SidebarGroup,
  SidebarHeader,
} from "@/components/ui/sidebar"
import { Separator } from "./ui/separator"
import History from "./History"

export function AppSidebar() {
  return (
    <Sidebar className="fixed">
      <div className="flex h-13 w-full flex-col justify-end">
        <SidebarHeader className="">History</SidebarHeader>
        <Separator></Separator>
      </div>
      <History></History>

      <SidebarContent>
        <SidebarGroup />
        <SidebarGroup />
      </SidebarContent>
      <SidebarFooter />
    </Sidebar>
  )
}
