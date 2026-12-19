import logo from "@/assets/Logo.webp"

export default function Preprompt({ name }: { name: string }) {
  return (
    <div className="flex w-full flex-col items-center justify-center px-4 py-10">
      <img
        src={logo}
        alt="HumanForYou"
        className="mb-10 w-[80%] md:mb-20 md:w-[70%] lg:w-1/2"
      />
      <div className="flex flex-col items-center gap-3">
        <h1 className="text-center font-['LogoFont'] text-3xl text-[#8CC274] sm:text-3xl md:text-4xl lg:text-6xl">
          Hello, {name}. How can we help?
        </h1>
        <p className="max-w-xl text-center text-sm text-muted-foreground sm:text-base">
          Ask about approved company information, or start a conversation with
          your local assistant.
        </p>
      </div>
    </div>
  )
}
