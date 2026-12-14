import logo from "@/assets/Logo.webp"

export default function Preprompt() {
  return (
    <>
      <div className="flex h-1/2 w-full flex-col items-center justify-center gap-20 pt-20">
        <img
          src={logo}
          className="mx-20 w-8/10 sm:w-8/10 md:w-7/10 lg:w-1/2"
        ></img>
        <span className="mx-4 text-center font-['LogoFont'] text-3xl text-[#8CC274] sm:text-3xl md:text-4xl lg:text-6xl">
          Hello, there Nacer how may we help you?
        </span>
      </div>
    </>
  )
}
