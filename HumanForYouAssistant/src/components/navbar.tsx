import { UserCircleIcon } from "@phosphor-icons/react"
import { MenubarDemo } from "./MenuBar"
import { Button } from "./ui/button"

export default function Navbar() {
  return (
    <div className="flex h-13 w-full items-center justify-center gap-4 border-b bg-sidebar px-2 py-2">
      <MenubarDemo></MenubarDemo>
      <Button className="flex size-7! h-10 w-10 items-center justify-center gap-2 rounded-full [&_svg]:size-5!">
        <UserCircleIcon />
      </Button>
    </div>
  )
}
