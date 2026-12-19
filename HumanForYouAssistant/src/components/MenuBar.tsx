import {
  Menubar,
  MenubarContent,
  MenubarGroup,
  MenubarItem,
  MenubarLabel,
  MenubarMenu,
  MenubarRadioGroup,
  MenubarRadioItem,
  MenubarSeparator,
  MenubarShortcut,
  MenubarTrigger,
} from "@/components/ui/menubar"
import { useTheme } from "./theme-provider"
import type { AuthUser } from "@/lib/api"

interface MenubarDemoProps {
  user: AuthUser
  onNewChat: () => void
  onLogout: () => void
}

export function MenubarDemo({
  user,
  onNewChat,
  onLogout,
}: MenubarDemoProps) {
  const { theme, setTheme } = useTheme()

  return (
    <Menubar className="z-50 shrink-0 border-0 bg-transparent p-0">
      <MenubarMenu>
        <MenubarTrigger>Menu</MenubarTrigger>
        <MenubarContent className="min-w-52">
          <MenubarGroup>
            <MenubarLabel inset>File</MenubarLabel>
            <MenubarItem onClick={onNewChat}>
              New chat <MenubarShortcut>Ctrl+Shift+O</MenubarShortcut>
            </MenubarItem>
          </MenubarGroup>
          <MenubarSeparator />
          <MenubarGroup>
            <MenubarLabel inset>Appearance</MenubarLabel>
            <MenubarRadioGroup
              value={theme}
              onValueChange={(value) => {
                if (
                  value === "light" ||
                  value === "dark" ||
                  value === "system"
                ) {
                  setTheme(value)
                }
              }}
            >
              <MenubarRadioItem value="light">
                Light
              </MenubarRadioItem>
              <MenubarRadioItem value="dark">
                Dark
              </MenubarRadioItem>
              <MenubarRadioItem value="system">
                System
              </MenubarRadioItem>
            </MenubarRadioGroup>
          </MenubarGroup>
          <MenubarSeparator />
          <MenubarGroup>
            <MenubarLabel inset>{user.display_name}</MenubarLabel>
            <MenubarLabel inset className="capitalize">
              {user.role}
            </MenubarLabel>
            <MenubarItem variant="destructive" onClick={onLogout}>
              Sign out
            </MenubarItem>
          </MenubarGroup>
        </MenubarContent>
      </MenubarMenu>
    </Menubar>
  )
}
