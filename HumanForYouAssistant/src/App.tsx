import { Button } from "@/components/ui/button"
import { AppSidebar } from "./components/app-sidebar"
import Layout from "./Layout"
import Navbar from "./components/navbar"
import Preprompt from "./components/PrePrompt"
import { TextareaDemo } from "./components/TextArea"
import { SidebarTrigger } from "@/components/ui/sidebar"
import {
  ArrowBendRightUpIcon,
  ArrowRightIcon,
  PlusIcon,
} from "@phosphor-icons/react"

import { Field, FieldDescription, FieldLabel } from "./components/ui/field"

export function App() {
  return (
    <div className="h-full w-full overflow-x-hidden">
      <Layout>
        <Navbar></Navbar>
        <SidebarTrigger className="size-8! [&_svg]:size-5!" />
        <Preprompt></Preprompt>
        <div className="flex w-full flex-col items-center justify-end py-20">
          <div className="flex w-9/10 gap-4 sm:w-9/10 md:w-9/10 lg:w-5/10">
            <Button className="size-17 shrink-0">
              <PlusIcon weight="bold" />
            </Button>
            <TextareaDemo></TextareaDemo>
            <Button className="size-17 shrink-0">
              <ArrowBendRightUpIcon weight="bold" />
            </Button>
          </div>
          <div className="mt-4 flex w-9/10 gap-4 text-center sm:w-9/10 md:w-9/10 lg:w-5/10">
            <Field className="text-center">
              <FieldDescription className="text-center">
                The results provided by AI are not to be automatically
                interpreted as correct
              </FieldDescription>
            </Field>
          </div>
        </div>
      </Layout>
    </div>
  )
}

export default App
