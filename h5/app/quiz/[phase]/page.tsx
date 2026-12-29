import { notFound } from "next/navigation";
import { Quiz } from "@/components/quiz";

export const dynamicParams = false;
export const generateStaticParams = () => [{ phase: "pre" }, { phase: "post" }];

export default async function Page({ params }: PageProps<"/quiz/[phase]">) {
  const { phase } = await params;
  if (phase !== "pre" && phase !== "post") notFound();
  return <Quiz key={phase} phase={phase} />;
}
