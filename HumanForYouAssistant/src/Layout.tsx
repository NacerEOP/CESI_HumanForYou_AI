import { SidebarProvider } from "@/components/ui/sidebar"
import {
  AppSidebar,
  type AppSidebarProps,
} from "@/components/app-sidebar"

interface LayoutProps extends AppSidebarProps {
  children: React.ReactNode
}

export default function Layout({
  children,
  ...sidebarProps
}: LayoutProps) {
  return (
    <SidebarProvider>
      <AppSidebar {...sidebarProps} />
      <main className="h-dvh min-h-0 min-w-0 w-full overflow-hidden">
        {children}
      </main>
    </SidebarProvider>
  )
}
