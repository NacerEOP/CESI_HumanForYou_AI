import { Field, FieldDescription, FieldLabel } from "../components/ui/field"
export default function History() {
  return (
    <div className="flex h-full items-center justify-center">
      <Field className="text-center">
        <FieldDescription className="text-center">
          Nothing to see here for now, your history will be shown here once you
          start using the assistant
        </FieldDescription>
      </Field>
    </div>
  )
}
