/////////////////////////////////////////////////////////////
// Created by: Synopsys DC Ultra(TM) in wire load mode
// Version   : O-2018.06-SP1
// Date      : Sun Aug 24 17:48:53 2025
/////////////////////////////////////////////////////////////


module mult_4x4_seq ( clk, in, w, out );
  input [3:0] in;
  input [3:0] w;
  output [7:0] out;
  input clk;
  wire   n44, n45, n46, n47, n48, n49, n50, n51, n52, n53, n54, n55, n56, n57,
         \out[0] , n59, n60, n61, n62, n63, n64, n65, n66, n67, n68, n69, n70,
         n71, n72, n73, n74, n75, n76, n77, n78, n79, n80, n81, n82, n83, n84,
         n85, n86, n87, n88, n89, n90, n91, n92, n93, n94, n95, n96, n97, n98,
         n99, n100, n101, n102, n103;
  wire   [3:0] in_reg;
  wire   [3:0] w_reg;
  assign out[1] = \out[0] ;
  assign out[0] = \out[0] ;

  DFFHQNx1_ASAP7_75t_R \in_reg_reg[3]  ( .D(n53), .CLK(clk), .QN(in_reg[3]) );
  DFFHQNx1_ASAP7_75t_R \in_reg_reg[2]  ( .D(n52), .CLK(clk), .QN(in_reg[2]) );
  DFFHQNx1_ASAP7_75t_R \in_reg_reg[1]  ( .D(n51), .CLK(clk), .QN(in_reg[1]) );
  DFFHQNx1_ASAP7_75t_R \in_reg_reg[0]  ( .D(n50), .CLK(clk), .QN(in_reg[0]) );
  DFFHQNx1_ASAP7_75t_R \w_reg_reg[3]  ( .D(n49), .CLK(clk), .QN(w_reg[3]) );
  DFFHQNx1_ASAP7_75t_R \w_reg_reg[2]  ( .D(n48), .CLK(clk), .QN(w_reg[2]) );
  DFFHQNx1_ASAP7_75t_R \w_reg_reg[1]  ( .D(n47), .CLK(clk), .QN(w_reg[1]) );
  DFFHQNx1_ASAP7_75t_R \w_reg_reg[0]  ( .D(n46), .CLK(clk), .QN(w_reg[0]) );
  DFFHQNx1_ASAP7_75t_R \out_reg[7]  ( .D(n57), .CLK(clk), .QN(out[7]) );
  DFFHQNx1_ASAP7_75t_R \out_reg[6]  ( .D(n54), .CLK(clk), .QN(out[6]) );
  DFFHQNx1_ASAP7_75t_R \out_reg[5]  ( .D(n45), .CLK(clk), .QN(out[5]) );
  DFFHQNx1_ASAP7_75t_R \out_reg[4]  ( .D(n55), .CLK(clk), .QN(out[4]) );
  DFFHQNx1_ASAP7_75t_R \out_reg[3]  ( .D(n44), .CLK(clk), .QN(out[3]) );
  DFFHQNx1_ASAP7_75t_R \out_reg[2]  ( .D(n56), .CLK(clk), .QN(out[2]) );
  TIELOx1_ASAP7_75t_R U61 ( .L(\out[0] ) );
  AOI22xp33_ASAP7_75t_R U62 ( .A1(w_reg[2]), .A2(in_reg[2]), .B1(in_reg[3]), 
        .B2(w_reg[1]), .Y(n80) );
  AOI22xp33_ASAP7_75t_R U63 ( .A1(w_reg[2]), .A2(in_reg[1]), .B1(in_reg[2]), 
        .B2(w_reg[1]), .Y(n71) );
  OAI21xp33_ASAP7_75t_R U64 ( .A1(n71), .A2(n72), .B(n69), .Y(n83) );
  OAI21xp33_ASAP7_75t_R U65 ( .A1(n80), .A2(n79), .B(n78), .Y(n85) );
  OAI21xp33_ASAP7_75t_R U66 ( .A1(n73), .A2(n71), .B(n72), .Y(n70) );
  OAI21xp33_ASAP7_75t_R U67 ( .A1(n63), .A2(n67), .B(n62), .Y(n61) );
  INVxp33_ASAP7_75t_R U68 ( .A(in[3]), .Y(n53) );
  INVxp33_ASAP7_75t_R U69 ( .A(in[2]), .Y(n52) );
  INVxp33_ASAP7_75t_R U70 ( .A(in[1]), .Y(n51) );
  INVxp33_ASAP7_75t_R U71 ( .A(in[0]), .Y(n50) );
  INVxp33_ASAP7_75t_R U72 ( .A(w[3]), .Y(n49) );
  INVxp33_ASAP7_75t_R U73 ( .A(w[2]), .Y(n48) );
  INVxp33_ASAP7_75t_R U74 ( .A(w[1]), .Y(n47) );
  INVxp33_ASAP7_75t_R U75 ( .A(w[0]), .Y(n46) );
  NAND2xp33_ASAP7_75t_R U76 ( .A(w_reg[1]), .B(in_reg[1]), .Y(n60) );
  NAND2xp33_ASAP7_75t_R U77 ( .A(w_reg[2]), .B(in_reg[0]), .Y(n59) );
  NAND2xp33_ASAP7_75t_R U78 ( .A(n60), .B(n59), .Y(n68) );
  INVxp33_ASAP7_75t_R U79 ( .A(n68), .Y(n63) );
  NAND2xp33_ASAP7_75t_R U80 ( .A(in_reg[2]), .B(w_reg[0]), .Y(n62) );
  AND4x1_ASAP7_75t_R U81 ( .A(w_reg[2]), .B(w_reg[1]), .C(in_reg[1]), .D(
        in_reg[0]), .Y(n67) );
  OAI31xp33_ASAP7_75t_R U82 ( .A1(n63), .A2(n62), .A3(n67), .B(n61), .Y(n56)
         );
  NAND2xp33_ASAP7_75t_R U83 ( .A(w_reg[3]), .B(in_reg[0]), .Y(n72) );
  NAND4xp25_ASAP7_75t_R U84 ( .A(w_reg[2]), .B(in_reg[2]), .C(w_reg[1]), .D(
        in_reg[1]), .Y(n69) );
  NAND4xp25_ASAP7_75t_R U85 ( .A(w_reg[2]), .B(in_reg[2]), .C(in_reg[3]), .D(
        w_reg[1]), .Y(n78) );
  INVxp33_ASAP7_75t_R U86 ( .A(n80), .Y(n65) );
  NAND2xp33_ASAP7_75t_R U87 ( .A(w_reg[3]), .B(in_reg[1]), .Y(n79) );
  NAND3xp33_ASAP7_75t_R U88 ( .A(n79), .B(n78), .C(n65), .Y(n64) );
  A2O1A1Ixp33_ASAP7_75t_R U89 ( .A1(n78), .A2(n65), .B(n79), .C(n64), .Y(n84)
         );
  INVxp33_ASAP7_75t_R U90 ( .A(n84), .Y(n66) );
  HAxp5_ASAP7_75t_R U91 ( .A(n83), .B(n66), .SN(n75) );
  AOI31xp33_ASAP7_75t_R U92 ( .A1(w_reg[0]), .A2(in_reg[2]), .A3(n68), .B(n67), 
        .Y(n102) );
  INVxp33_ASAP7_75t_R U93 ( .A(n69), .Y(n73) );
  OAI31xp33_ASAP7_75t_R U94 ( .A1(n73), .A2(n72), .A3(n71), .B(n70), .Y(n101)
         );
  NAND2xp33_ASAP7_75t_R U95 ( .A(in_reg[3]), .B(w_reg[0]), .Y(n100) );
  MAJIxp5_ASAP7_75t_R U96 ( .A(n102), .B(n101), .C(n100), .Y(n74) );
  NAND2xp33_ASAP7_75t_R U97 ( .A(n75), .B(n74), .Y(n99) );
  OAI21xp33_ASAP7_75t_R U98 ( .A1(n75), .A2(n74), .B(n99), .Y(n55) );
  NAND4xp25_ASAP7_75t_R U99 ( .A(w_reg[2]), .B(in_reg[2]), .C(in_reg[3]), .D(
        w_reg[3]), .Y(n76) );
  INVxp33_ASAP7_75t_R U100 ( .A(n76), .Y(n93) );
  AND2x2_ASAP7_75t_R U101 ( .A(w_reg[2]), .B(in_reg[3]), .Y(n77) );
  A2O1A1Ixp33_ASAP7_75t_R U102 ( .A1(w_reg[3]), .A2(in_reg[2]), .B(n77), .C(
        n76), .Y(n86) );
  INVxp33_ASAP7_75t_R U103 ( .A(n86), .Y(n81) );
  NAND2xp33_ASAP7_75t_R U104 ( .A(n81), .B(n85), .Y(n91) );
  NAND2xp33_ASAP7_75t_R U105 ( .A(w_reg[2]), .B(in_reg[2]), .Y(n82) );
  NAND3xp33_ASAP7_75t_R U106 ( .A(in_reg[3]), .B(w_reg[3]), .C(n82), .Y(n90)
         );
  NOR2xp33_ASAP7_75t_R U107 ( .A(n91), .B(n90), .Y(n92) );
  NAND2xp33_ASAP7_75t_R U108 ( .A(n84), .B(n83), .Y(n88) );
  XOR2xp5_ASAP7_75t_R U109 ( .A(n86), .B(n85), .Y(n87) );
  NOR2xp33_ASAP7_75t_R U110 ( .A(n88), .B(n87), .Y(n89) );
  HAxp5_ASAP7_75t_R U111 ( .A(n88), .B(n87), .SN(n98) );
  NOR2xp33_ASAP7_75t_R U112 ( .A(n99), .B(n98), .Y(n97) );
  NOR2xp33_ASAP7_75t_R U113 ( .A(n89), .B(n97), .Y(n96) );
  HAxp5_ASAP7_75t_R U114 ( .A(n91), .B(n90), .SN(n95) );
  NOR2xp33_ASAP7_75t_R U115 ( .A(n96), .B(n95), .Y(n94) );
  NOR3xp33_ASAP7_75t_R U116 ( .A(n93), .B(n92), .C(n94), .Y(n57) );
  AO21x1_ASAP7_75t_R U117 ( .A1(n96), .A2(n95), .B(n94), .Y(n54) );
  AO21x1_ASAP7_75t_R U118 ( .A1(n99), .A2(n98), .B(n97), .Y(n45) );
  INVxp33_ASAP7_75t_R U119 ( .A(n100), .Y(n103) );
  FAx1_ASAP7_75t_R U120 ( .A(n103), .B(n102), .CI(n101), .SN(n44) );
endmodule

