import { type ReactNode, useEffect } from "react";
import { Link } from "react-router";

/** The head of each page: where it is, what it is about, and what can be done. */
export function Head(props: {
  trail: { name: string; to: string }[];
  title: ReactNode;
  name: string;
  side?: ReactNode;
  children?: ReactNode;
}) {
  useEffect(() => {
    document.title = `${props.name} · mlteam`;
  }, [props.name]);
  return (
    <header className="page-head">
      <nav aria-label="Where you are">
        <ol className="trail">
          {props.trail.map((one) => (
            <li key={one.to}>
              <Link to={one.to}>{one.name}</Link>
            </li>
          ))}
          <li aria-current="page">{props.name}</li>
        </ol>
      </nav>
      <div className="page-title">
        <h1>{props.title}</h1>
        {props.side}
      </div>
      {props.children}
    </header>
  );
}
